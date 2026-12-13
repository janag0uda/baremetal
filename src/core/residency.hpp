#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <mutex>

namespace baremetal {

// Keeps mapped Metal weight buffers wired in GPU residency while requests are
// active via a 500ms GCD heartbeat, and automatically releases them after
// `keep_alive_sec` of idle time so macOS can reclaim unified RAM cleanly.
// Adapted from splash-m1's Residency design for Apple7/8 (M1/M2) GPUs.
class MetalResidency {
    __strong id<MTLCommandQueue> commands_ = nil;
    __strong id<MTLResidencySet> set_ = nil;
    __strong id<MTLCommandQueue> release_queue_ = nil;
    __strong id<MTLBuffer> release_target_ = nil;
    __strong dispatch_queue_t queue_ = nil;
    __strong dispatch_source_t heartbeat_ = nil;
    std::chrono::duration<double> keep_alive_{120.0};
    mutable std::mutex mu_;
    std::chrono::steady_clock::time_point last_use_{};
    bool enabled_ = false;
    bool held_ = false;
    uint64_t bytes_ = 0;

    static constexpr uint64_t kBeatNs = 500ULL * NSEC_PER_MSEC;

    void beat_locked_queue() {
        if (@available(macOS 15.0, *)) {
            bool lapsed = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                lapsed = (std::chrono::steady_clock::now() - last_use_) >= keep_alive_;
                held_ = !lapsed;
            }
            if (!lapsed) {
                [set_ requestResidency];
                return;
            }
            dispatch_source_set_timer(heartbeat_, DISPATCH_TIME_FOREVER, 0, 0);
            release_on_queue();
        }
    }

    void release_on_queue() {
        if (@available(macOS 15.0, *)) {
            if (!set_) return;
            [set_ endResidency];
            if (release_queue_ && release_target_) {
                id<MTLCommandBuffer> cmd = [release_queue_ commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                [blit fillBuffer:release_target_ range:NSMakeRange(0, 1) value:0];
                [blit endEncoding];
                [cmd commit];
            }
        }
    }

public:
    MetalResidency() = default;

    ~MetalResidency() { shutdown(); }

    MetalResidency(const MetalResidency&) = delete;
    MetalResidency& operator=(const MetalResidency&) = delete;

    bool init(id<MTLDevice> device, id<MTLCommandQueue> commands, double keep_alive_sec) {
        if (keep_alive_sec <= 0.0 || !device || !commands) return false;
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            NSError* err = nil;
            id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:desc error:&err];
            if (!rs) return false;
            id<MTLCommandQueue> rq = [device newCommandQueue];
            id<MTLBuffer> rt = [device newBufferWithLength:1 options:MTLResourceStorageModePrivate];
            if (!rq || !rt) return false;

            commands_ = commands;
            set_ = rs;
            release_queue_ = rq;
            release_target_ = rt;
            keep_alive_ = std::chrono::duration<double>(keep_alive_sec);
            [commands_ addResidencySet:set_];

            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_autorelease_frequency(
                DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
            queue_ = dispatch_queue_create("baremetal.metal.residency", attr);
            heartbeat_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
            dispatch_source_set_event_handler(heartbeat_, ^{ beat_locked_queue(); });
            dispatch_activate(heartbeat_);
            enabled_ = true;
            return true;
        }
        return false;
    }

    void shutdown() {
        if (!enabled_) return;
        enabled_ = false;
        if (heartbeat_) {
            dispatch_source_cancel(heartbeat_);
        }
        if (queue_) {
            dispatch_sync(queue_, ^{
                @autoreleasepool {
                    if (@available(macOS 15.0, *)) {
                        if (commands_ && set_) [commands_ removeResidencySet:set_];
                        bool was_held = false;
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            was_held = held_;
                            held_ = false;
                        }
                        if (was_held) release_on_queue();
                    }
                }
            });
        }
        heartbeat_ = nil;
        queue_ = nil;
        set_ = nil;
        commands_ = nil;
        release_queue_ = nil;
        release_target_ = nil;
    }

    // Batch-register an array of weight buffers and request residency immediately.
    void add_buffers(const std::vector<id<MTLBuffer>>& bufs) {
        if (!enabled_ || bufs.empty()) return;
        if (@available(macOS 15.0, *)) {
            uint64_t added = 0;
            dispatch_sync(queue_, ^{
                @autoreleasepool {
                    for (id<MTLBuffer> b : bufs) {
                        if (b) [set_ addAllocation:b];
                    }
                    [set_ commit];
                    [set_ requestResidency];
                }
            });
            for (id<MTLBuffer> b : bufs) {
                if (b) added += (uint64_t)b.allocatedSize;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                bytes_ += added;
            }
            use();
        }
    }

    // Touch residency on every forward pass; re-arms heartbeat off the hot thread if lapsed.
    void use() {
        if (!enabled_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_use_ = std::chrono::steady_clock::now();
            if (held_ || bytes_ == 0) return;
            held_ = true;
        }
        if (@available(macOS 15.0, *)) {
            dispatch_async(queue_, ^{
                [set_ requestResidency];
                dispatch_source_set_timer(heartbeat_, dispatch_time(DISPATCH_TIME_NOW, kBeatNs),
                                          kBeatNs, kBeatNs / 10);
            });
        }
    }

    bool active() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_ && held_;
    }

    uint64_t resident_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (enabled_ && held_) ? bytes_ : 0;
    }

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_ ? bytes_ : 0;
    }
};

} // namespace baremetal
