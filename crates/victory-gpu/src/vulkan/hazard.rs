//! Pure Vulkan resource hazard planning. The planner is deliberately independent
//! of a device so its dependency decisions can be covered by CPU-only tests.

use std::collections::{HashMap, HashSet};

use ash::vk;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ResourceId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResourceKind {
    Buffer,
    StorageImage,
    ColorAttachment,
    DepthAttachment,
    TransferDestination,
}

#[derive(Clone, Copy, Debug)]
pub struct ResourceUse {
    pub stage: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
    pub layout: vk::ImageLayout,
    pub writes: bool,
    pub kind: ResourceKind,
}

impl ResourceUse {
    pub fn compute_uav_write() -> Self {
        Self {
            stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
            access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
            layout: vk::ImageLayout::GENERAL,
            writes: true,
            kind: ResourceKind::StorageImage,
        }
    }

    pub fn shader_read(stage: vk::PipelineStageFlags2) -> Self {
        Self {
            stage,
            access: vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::SHADER_STORAGE_READ,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            writes: false,
            kind: ResourceKind::StorageImage,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ResourceBarrier {
    pub resource: ResourceId,
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
    pub old_layout: vk::ImageLayout,
    pub new_layout: vk::ImageLayout,
    pub is_image: bool,
}

#[derive(Clone, Copy, Debug)]
struct LastUse {
    usage: ResourceUse,
}

/// Tracks the most recent use per canonical resource and groups all dependencies
/// accumulated between command emission points into a single barrier batch.
#[derive(Default)]
pub struct HazardTracker {
    aliases: HashMap<ResourceId, ResourceId>,
    last: HashMap<ResourceId, LastUse>,
    pub dirty_uav_buffers: HashSet<ResourceId>,
    pub dirty_storage_images: HashSet<ResourceId>,
    pub dirty_color_rts: HashSet<ResourceId>,
    pub dirty_depth_rts: HashSet<ResourceId>,
    pub dirty_transfer_dst: HashSet<ResourceId>,
    pending: Vec<ResourceBarrier>,
    pending_uav_stage: vk::PipelineStageFlags2,
    pending_uav_access: vk::AccessFlags2,
}

impl HazardTracker {
    pub fn mark_global_uav_write(&mut self, stage: vk::PipelineStageFlags2) {
        self.pending_uav_stage |= stage;
        self.pending_uav_access |= vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }

    pub fn take_global_uav_dependency(
        &mut self,
    ) -> Option<(vk::PipelineStageFlags2, vk::AccessFlags2)> {
        if self.pending_uav_stage.is_empty() {
            return None;
        }
        let result = (self.pending_uav_stage, self.pending_uav_access);
        self.pending_uav_stage = vk::PipelineStageFlags2::empty();
        self.pending_uav_access = vk::AccessFlags2::empty();
        Some(result)
    }

    pub fn has_global_uav_dependency(&self) -> bool {
        !self.pending_uav_stage.is_empty()
    }

    fn canonical(&self, mut resource: ResourceId) -> ResourceId {
        let mut depth = 0;
        while let Some(&next) = self.aliases.get(&resource) {
            resource = next;
            depth += 1;
            if depth == 32 {
                break;
            }
        }
        resource
    }

    pub fn alias(&mut self, alias: ResourceId, backing: ResourceId) {
        let backing = self.canonical(backing);
        if alias != backing {
            self.aliases.insert(alias, backing);
        }
    }

    pub fn transition(&mut self, resource: ResourceId, next: ResourceUse) -> bool {
        let resource = self.canonical(resource);
        let previous = self.last.get(&resource).copied();
        let needs = previous.is_some_and(|p| {
            p.usage.writes
                || next.writes
                || (p.usage.layout != next.layout
                    && (p.usage.kind != ResourceKind::Buffer || next.kind != ResourceKind::Buffer))
        });
        if let Some(previous) = previous
            && needs
        {
            let prev = previous.usage;
            self.pending.push(ResourceBarrier {
                resource,
                src_stage: prev.stage,
                src_access: prev.access,
                dst_stage: next.stage,
                dst_access: next.access,
                old_layout: prev.layout,
                new_layout: next.layout,
                is_image: prev.kind != ResourceKind::Buffer || next.kind != ResourceKind::Buffer,
            });
        }
        self.last.insert(resource, LastUse { usage: next });
        let dirty = match next.kind {
            ResourceKind::Buffer if next.writes => Some(&mut self.dirty_uav_buffers),
            ResourceKind::StorageImage if next.writes => Some(&mut self.dirty_storage_images),
            ResourceKind::ColorAttachment if next.writes => Some(&mut self.dirty_color_rts),
            ResourceKind::DepthAttachment if next.writes => Some(&mut self.dirty_depth_rts),
            ResourceKind::TransferDestination if next.writes => Some(&mut self.dirty_transfer_dst),
            _ => None,
        };
        if let Some(set) = dirty {
            set.insert(resource);
        }
        needs
    }

    pub fn take_barrier_batch(&mut self) -> Vec<ResourceBarrier> {
        std::mem::take(&mut self.pending)
    }

    pub fn has_pending_barriers(&self) -> bool {
        !self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn use_at(
        stage: vk::PipelineStageFlags2,
        access: vk::AccessFlags2,
        layout: vk::ImageLayout,
        writes: bool,
        kind: ResourceKind,
    ) -> ResourceUse {
        ResourceUse {
            stage,
            access,
            layout,
            writes,
            kind,
        }
    }

    #[test]
    fn uav_write_to_srv_read_creates_compute_dependency() {
        let mut h = HazardTracker::default();
        h.transition(ResourceId(1), ResourceUse::compute_uav_write());
        assert!(h.transition(
            ResourceId(1),
            ResourceUse::shader_read(vk::PipelineStageFlags2::FRAGMENT_SHADER)
        ));
        let b = h.take_barrier_batch();
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b[0].dst_stage, vk::PipelineStageFlags2::FRAGMENT_SHADER);
    }

    #[test]
    fn uav_write_to_execute_indirect_is_visible_to_draw_indirect() {
        let mut h = HazardTracker::default();
        h.transition(
            ResourceId(2),
            use_at(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::ImageLayout::UNDEFINED,
                true,
                ResourceKind::Buffer,
            ),
        );
        h.transition(
            ResourceId(2),
            use_at(
                vk::PipelineStageFlags2::DRAW_INDIRECT,
                vk::AccessFlags2::INDIRECT_COMMAND_READ,
                vk::ImageLayout::UNDEFINED,
                false,
                ResourceKind::Buffer,
            ),
        );
        assert_eq!(
            h.take_barrier_batch()[0].dst_access,
            vk::AccessFlags2::INDIRECT_COMMAND_READ
        );
    }

    #[test]
    fn read_only_draw_followed_by_uav_barrier_has_no_dependency() {
        let mut h = HazardTracker::default();
        h.transition(
            ResourceId(3),
            use_at(
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                false,
                ResourceKind::StorageImage,
            ),
        );
        assert!(!h.transition(
            ResourceId(3),
            use_at(
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                false,
                ResourceKind::StorageImage
            )
        ));
        assert!(!h.has_pending_barriers());
    }

    #[test]
    fn multiple_layout_transitions_are_grouped_into_one_batch() {
        let mut h = HazardTracker::default();
        for id in 10..16 {
            h.transition(
                ResourceId(id),
                use_at(
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    true,
                    ResourceKind::ColorAttachment,
                ),
            );
            h.transition(
                ResourceId(id),
                ResourceUse::shader_read(vk::PipelineStageFlags2::FRAGMENT_SHADER),
            );
        }
        assert_eq!(h.take_barrier_batch().len(), 6);
    }

    #[test]
    fn color_attachment_write_to_sampled_read_transitions_layout() {
        let mut h = HazardTracker::default();
        h.transition(
            ResourceId(20),
            use_at(
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                true,
                ResourceKind::ColorAttachment,
            ),
        );
        h.transition(
            ResourceId(20),
            ResourceUse::shader_read(vk::PipelineStageFlags2::FRAGMENT_SHADER),
        );
        assert_eq!(
            h.take_barrier_batch()[0].new_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
    }

    #[test]
    fn depth_write_to_depth_read_is_ordered() {
        let mut h = HazardTracker::default();
        h.transition(
            ResourceId(21),
            use_at(
                vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                true,
                ResourceKind::DepthAttachment,
            ),
        );
        h.transition(
            ResourceId(21),
            use_at(
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
                false,
                ResourceKind::DepthAttachment,
            ),
        );
        assert_eq!(
            h.take_barrier_batch()[0].src_access,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
        );
    }

    #[test]
    fn transfer_destination_to_shader_read_is_ordered() {
        let mut h = HazardTracker::default();
        h.transition(
            ResourceId(22),
            use_at(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                true,
                ResourceKind::TransferDestination,
            ),
        );
        h.transition(
            ResourceId(22),
            ResourceUse::shader_read(vk::PipelineStageFlags2::COMPUTE_SHADER),
        );
        assert_eq!(
            h.take_barrier_batch()[0].src_stage,
            vk::PipelineStageFlags2::TRANSFER
        );
    }

    #[test]
    fn aliased_buffer_ids_share_one_hazard_history() {
        let mut h = HazardTracker::default();
        h.alias(ResourceId(31), ResourceId(30));
        h.transition(
            ResourceId(30),
            use_at(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::ImageLayout::UNDEFINED,
                true,
                ResourceKind::Buffer,
            ),
        );
        h.transition(
            ResourceId(31),
            use_at(
                vk::PipelineStageFlags2::VERTEX_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
                vk::ImageLayout::UNDEFINED,
                false,
                ResourceKind::Buffer,
            ),
        );
        assert_eq!(h.take_barrier_batch().len(), 1);
    }

    #[test]
    fn explicit_uav_barrier_is_omitted_without_pending_writes() {
        let mut h = HazardTracker::default();
        assert!(!h.has_global_uav_dependency());
        h.mark_global_uav_write(vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert!(h.has_global_uav_dependency());
        assert_eq!(
            h.take_global_uav_dependency(),
            Some((
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE
            ))
        );
        assert!(!h.has_global_uav_dependency());
    }
}
