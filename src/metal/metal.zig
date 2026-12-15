//! Minimal Metal compute driver used by the native graph runtime. The public
//! surface deliberately matches the CUDA and OpenCL packages.
//!
//! Metal is reached through the Objective-C runtime directly (see objc.zig):
//! no Objective-C sources, headers or translate-c are involved. Ownership
//! follows the Cocoa rules by hand: objects from `new…`/`Create` calls are
//! owned and released here, everything else is autoreleased and only lives
//! until the surrounding pool pops.

const std = @import("std");
const objc = @import("objc.zig");

const Id = objc.Id;
const Sel = objc.Sel;
const msgSend = objc.msgSend;
const sel = objc.sel;

pub const is_metal = true;
pub const Error = error{Metal};

pub const DevicePtr = extern struct {
    buffer: ?*anyopaque,
    offset: usize,
};
pub const null_ptr: DevicePtr = .{ .buffer = null, .offset = 0 };
pub const Dim = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };

extern fn MTLCreateSystemDefaultDevice() ?Id;

const MTLSize = extern struct { width: usize, height: usize, depth: usize };
const mtl_resource_storage_mode_shared: usize = 0;
const mtl_command_buffer_status_error: usize = 5;

const allocator = std.heap.c_allocator;

threadlocal var current_context: ?Context = null;
threadlocal var error_buffer: [8192]u8 = undefined;
threadlocal var error_len: usize = 0;

pub fn lastError() []const u8 {
    return error_buffer[0..error_len];
}

fn setError(comptime format: []const u8, args: anytype) Error {
    const written: []const u8 = std.fmt.bufPrint(&error_buffer, format, args) catch &error_buffer;
    error_len = written.len;
    return Error.Metal;
}

/// Records an NSError's description, falling back to `fallback` when there is none.
fn setNSError(err: ?Id, fallback: []const u8) Error {
    const text = if (objc.errorDescription(err)) |description| std.mem.span(description) else fallback;
    return setError("{s}", .{text});
}

fn asId(pointer: ?*anyopaque) ?Id {
    return @ptrCast(pointer);
}

pub fn init() Error!void {}

const ContextState = struct {
    device: Id,
    queue: Id,
    /// The most recently committed command buffer, retained.
    last: ?Id = null,

    fn commandBuffer(self: *ContextState) ?Id {
        return msgSend(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBuffer"));
    }

    /// Commits `command` and keeps it as the buffer `synchronize` waits for.
    fn commit(self: *ContextState, command: Id) void {
        msgSend(fn (Id, Sel) callconv(.c) void)(command, sel("commit"));
        const previous = self.last;
        self.last = objc.retain(command);
        objc.release(previous);
    }

    /// Encodes and commits a blit from one buffer range to another.
    fn blit(self: *ContextState, source: Id, source_offset: usize, destination: Id, destination_offset: usize, bytes: usize) Error!void {
        const command = self.commandBuffer() orelse return setError("could not create a Metal command buffer", .{});
        const encoder = msgSend(fn (Id, Sel) callconv(.c) ?Id)(command, sel("blitCommandEncoder")) orelse
            return setError("could not create a Metal blit encoder", .{});
        msgSend(fn (Id, Sel, Id, usize, Id, usize, usize) callconv(.c) void)(
            encoder,
            sel("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
            source,
            source_offset,
            destination,
            destination_offset,
            bytes,
        );
        msgSend(fn (Id, Sel) callconv(.c) void)(encoder, sel("endEncoding"));
        self.commit(command);
    }
};

pub const Context = struct {
    ptr: *ContextState,

    pub fn init(ordinal: u32) Error!Context {
        const pool = objc.AutoreleasePool.push();
        defer pool.pop();
        const device = (if (ordinal == 0) MTLCreateSystemDefaultDevice() else null) orelse
            return setError("requested Metal device ordinal not found", .{});
        errdefer objc.release(device);
        const queue = msgSend(fn (Id, Sel) callconv(.c) ?Id)(device, sel("newCommandQueue")) orelse
            return setError("could not create a Metal command queue", .{});
        errdefer objc.release(queue);
        const state = allocator.create(ContextState) catch return setError("out of memory", .{});
        state.* = .{ .device = device, .queue = queue };
        const result: Context = .{ .ptr = state };
        current_context = result;
        return result;
    }

    pub fn deinit(self: Context) void {
        objc.release(self.ptr.last);
        objc.release(self.ptr.queue);
        objc.release(self.ptr.device);
        allocator.destroy(self.ptr);
        if (current_context != null and current_context.?.ptr == self.ptr) current_context = null;
    }

    pub fn makeCurrent(self: Context) Error!void {
        current_context = self;
    }

    pub fn synchronize(self: Context) Error!void {
        const command = self.ptr.last orelse return;
        self.ptr.last = null;
        defer objc.release(command);
        const pool = objc.AutoreleasePool.push();
        defer pool.pop();
        msgSend(fn (Id, Sel) callconv(.c) void)(command, sel("waitUntilCompleted"));
        const status = msgSend(fn (Id, Sel) callconv(.c) usize)(command, sel("status"));
        if (status == mtl_command_buffer_status_error) {
            const err = msgSend(fn (Id, Sel) callconv(.c) ?Id)(command, sel("error"));
            return setNSError(err, "unknown Metal error");
        }
    }
};

pub const Module = struct {
    context: *ContextState,
    library: Id,

    pub fn load(source: [:0]const u8) Error!Module {
        const context = current_context orelse return Error.Metal;
        const pool = objc.AutoreleasePool.push();
        defer pool.pop();
        const text = objc.string(source.ptr) orelse return setError("Metal source is not valid UTF-8", .{});
        const options_class = objc.class("MTLCompileOptions") orelse return setError("MTLCompileOptions class not found", .{});
        const options = msgSend(fn (objc.Class, Sel) callconv(.c) ?Id)(options_class, sel("new")) orelse
            return setError("could not create Metal compile options", .{});
        defer objc.release(options);
        msgSend(fn (Id, Sel, bool) callconv(.c) void)(options, sel("setFastMathEnabled:"), true);
        var err: ?Id = null;
        const library = msgSend(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(
            context.ptr.device,
            sel("newLibraryWithSource:options:error:"),
            text,
            options,
            &err,
        ) orelse return setNSError(err, "unknown Metal error");
        return .{ .context = context.ptr, .library = library };
    }

    pub fn unload(self: Module) void {
        objc.release(self.library);
    }

    pub fn function(self: Module, name: []const u8) Error!Function {
        var symbol: [256:0]u8 = undefined;
        if (name.len >= symbol.len) return Error.Metal;
        @memcpy(symbol[0..name.len], name);
        symbol[name.len] = 0;
        const pool = objc.AutoreleasePool.push();
        defer pool.pop();
        const ns_name = objc.string(&symbol) orelse return setError("Metal function name is not valid UTF-8", .{});
        const metal_function = msgSend(fn (Id, Sel, Id) callconv(.c) ?Id)(self.library, sel("newFunctionWithName:"), ns_name) orelse
            return setError("Metal function '{s}' was not found", .{name});
        defer objc.release(metal_function);
        var err: ?Id = null;
        const pipeline = msgSend(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(
            self.context.device,
            sel("newComputePipelineStateWithFunction:error:"),
            metal_function,
            &err,
        ) orelse return setNSError(err, "unknown Metal error");
        return .{ .context = self.context, .pipeline = pipeline };
    }
};

pub const Function = struct {
    context: *ContextState,
    pipeline: Id,

    pub fn deinit(self: Function) void {
        objc.release(self.pipeline);
    }

    pub fn launch(self: Function, grid: Dim, block: Dim, args: anytype) Error!void {
        if (grid.x == 0 or grid.y == 0 or grid.z == 0) return;
        if (block.x == 0 or block.y == 0 or block.z == 0) return;
        const field_names = comptime std.meta.fieldNames(@TypeOf(args));
        comptime var types: [field_names.len]type = undefined;
        inline for (field_names, 0..) |name, i| types[i] = @TypeOf(@field(args, name));
        // setBytes copies immediately, but it needs addressable values.
        var values: @Tuple(&types) = args;

        const pool = objc.AutoreleasePool.push();
        defer pool.pop();
        const command = self.context.commandBuffer() orelse
            return setError("could not create Metal command buffer or compute encoder", .{});
        const encoder = msgSend(fn (Id, Sel) callconv(.c) ?Id)(command, sel("computeCommandEncoder")) orelse
            return setError("could not create Metal command buffer or compute encoder", .{});
        msgSend(fn (Id, Sel, Id) callconv(.c) void)(encoder, sel("setComputePipelineState:"), self.pipeline);
        inline for (field_names, 0..) |name, i| {
            const value = &@field(values, name);
            if (@TypeOf(value.*) == DevicePtr) {
                msgSend(fn (Id, Sel, ?Id, usize, usize) callconv(.c) void)(
                    encoder,
                    sel("setBuffer:offset:atIndex:"),
                    asId(value.buffer),
                    value.offset,
                    i,
                );
            } else {
                msgSend(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(
                    encoder,
                    sel("setBytes:length:atIndex:"),
                    value,
                    @sizeOf(@TypeOf(value.*)),
                    i,
                );
            }
        }
        msgSend(fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void)(
            encoder,
            sel("dispatchThreadgroups:threadsPerThreadgroup:"),
            .{ .width = grid.x, .height = grid.y, .depth = grid.z },
            .{ .width = block.x, .height = block.y, .depth = block.z },
        );
        msgSend(fn (Id, Sel) callconv(.c) void)(encoder, sel("endEncoding"));
        self.context.commit(command);
    }
};

/// `[buffer contents]` advanced to `ptr.offset`.
fn hostPointer(ptr: DevicePtr) [*]u8 {
    const contents = msgSend(fn (Id, Sel) callconv(.c) [*]u8)(asId(ptr.buffer).?, sel("contents"));
    return contents + ptr.offset;
}

pub fn Buffer(comptime T: type) type {
    return struct {
        const Self = @This();
        ptr: DevicePtr,
        len: usize,

        pub fn alloc(len: usize) Error!Self {
            if (len == 0) return .{ .ptr = null_ptr, .len = 0 };
            const context = current_context orelse return Error.Metal;
            const buffer = msgSend(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(
                context.ptr.device,
                sel("newBufferWithLength:options:"),
                len * @sizeOf(T),
                mtl_resource_storage_mode_shared,
            ) orelse return setError("could not allocate a Metal buffer", .{});
            return .{ .ptr = .{ .buffer = buffer, .offset = 0 }, .len = len };
        }

        pub fn free(self: Self) void {
            objc.release(asId(self.ptr.buffer));
        }

        pub fn upload(self: Self, host: []const T) Error!void {
            return self.uploadAt(0, host);
        }

        pub fn uploadAt(self: Self, offset: usize, host: []const T) Error!void {
            std.debug.assert(offset + host.len <= self.len);
            if (host.len == 0) return;
            // A direct shared-memory write must not overtake kernels already
            // reading this buffer. Synchronous uploads are uncommon graph
            // boundaries, so retire the queue before exposing the write.
            if (current_context) |context| try context.synchronize();
            const destination: DevicePtr = .{
                .buffer = self.ptr.buffer,
                .offset = self.ptr.offset + offset * @sizeOf(T),
            };
            @memcpy(hostPointer(destination)[0 .. host.len * @sizeOf(T)], std.mem.sliceAsBytes(host));
        }

        pub fn uploadAsync(self: Self, host: []const T) Error!void {
            std.debug.assert(host.len <= self.len);
            if (host.len == 0) return;
            const context = current_context orelse return Error.Metal;
            const pool = objc.AutoreleasePool.push();
            defer pool.pop();
            const bytes = host.len * @sizeOf(T);
            // The command buffer retains the staging buffer until the blit completes.
            const staging = msgSend(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) ?Id)(
                context.ptr.device,
                sel("newBufferWithBytes:length:options:"),
                host.ptr,
                bytes,
                mtl_resource_storage_mode_shared,
            ) orelse return setError("could not allocate a Metal upload buffer", .{});
            defer objc.release(staging);
            try context.ptr.blit(staging, 0, asId(self.ptr.buffer).?, self.ptr.offset, bytes);
        }

        pub fn download(self: Self, host: []T) Error!void {
            std.debug.assert(host.len <= self.len);
            if (current_context) |context| try context.synchronize();
            if (host.len != 0) @memcpy(std.mem.sliceAsBytes(host), hostPointer(self.ptr)[0 .. host.len * @sizeOf(T)]);
        }

        pub fn copy(self: Self, src: Self) Error!void {
            std.debug.assert(src.len <= self.len);
            if (src.len == 0 or self.ptr.buffer == null or src.ptr.buffer == null) return;
            const context = current_context orelse return Error.Metal;
            const pool = objc.AutoreleasePool.push();
            defer pool.pop();
            try context.ptr.blit(asId(src.ptr.buffer).?, src.ptr.offset, asId(self.ptr.buffer).?, self.ptr.offset, src.len * @sizeOf(T));
        }
    };
}
