//! Minimal Objective-C runtime access for the Metal driver: enough to send
//! messages, look up classes and manage reference counts without an
//! Objective-C compiler or translate-c.

const std = @import("std");

pub const Object = opaque {};
pub const Id = *Object;
pub const Class = *opaque {};
pub const Sel = *opaque {};

extern fn objc_getClass(name: [*:0]const u8) ?Class;
extern fn sel_registerName(name: [*:0]const u8) Sel;
extern fn objc_msgSend() void;
extern fn objc_retain(object: ?Id) ?Id;
extern fn objc_release(object: ?Id) void;
extern fn objc_autoreleasePoolPush() ?*anyopaque;
extern fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;

/// Returns `objc_msgSend` cast to the exact C signature of one message.
/// `Fn` must spell out the receiver and selector, e.g.
/// `fn (Id, Sel) callconv(.c) ?Id`. A signature that does not match the
/// method is undefined behaviour, so keep each cast next to its selector.
pub fn msgSend(comptime Fn: type) *const Fn {
    return @ptrCast(&objc_msgSend);
}

/// Registers `name` once per selector and caches it for later calls.
pub fn sel(comptime name: [:0]const u8) Sel {
    // Capturing `name` makes this a distinct type, so each selector gets its own slot.
    const Cache = struct {
        const selector_name = name;
        var value: ?Sel = null;
    };
    if (@atomicLoad(?Sel, &Cache.value, .monotonic)) |cached| return cached;
    const registered = sel_registerName(name.ptr);
    @atomicStore(?Sel, &Cache.value, registered, .monotonic);
    return registered;
}

pub fn class(comptime name: [:0]const u8) ?Class {
    return objc_getClass(name.ptr);
}

pub fn retain(object: Id) Id {
    return objc_retain(object).?;
}

pub fn release(object: ?Id) void {
    objc_release(object);
}

pub const AutoreleasePool = struct {
    handle: ?*anyopaque,

    pub fn push() AutoreleasePool {
        return .{ .handle = objc_autoreleasePoolPush() };
    }

    pub fn pop(self: AutoreleasePool) void {
        objc_autoreleasePoolPop(self.handle);
    }
};

/// `[NSString stringWithUTF8String:text]`, autoreleased.
pub fn string(text: [*:0]const u8) ?Id {
    const send = msgSend(fn (Class, Sel, [*:0]const u8) callconv(.c) ?Id);
    return send(class("NSString") orelse return null, sel("stringWithUTF8String:"), text);
}

/// `error.localizedDescription.UTF8String`, valid until the enclosing pool pops.
pub fn errorDescription(err: ?Id) ?[*:0]const u8 {
    const object = err orelse return null;
    const description = msgSend(fn (Id, Sel) callconv(.c) ?Id)(object, sel("localizedDescription")) orelse return null;
    return msgSend(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(description, sel("UTF8String"));
}
