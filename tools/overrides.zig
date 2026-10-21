//! `--set path=value` overrides for configuration structs, resolved by
//! comptime reflection over field names (nested structs use dotted paths), so
//! training ablations need no per-field flags.
const std = @import("std");

pub const Error = error{ UnknownField, InvalidValue, MissingEquals };

/// Assigns `value` to the field of `target` named by the dotted `path`.
/// Supports floats, integers, bools and nested structs.
pub fn apply(comptime T: type, target: *T, assignment: []const u8) Error!void {
	const eq = std.mem.indexOfScalar(u8, assignment, '=') orelse return error.MissingEquals;
	return setPath(T, target, assignment[0..eq], assignment[eq + 1 ..]);
}

fn setPath(comptime T: type, target: *T, path: []const u8, value: []const u8) Error!void {
	const dot = std.mem.indexOfScalar(u8, path, '.');
	const name = path[0 .. dot orelse path.len];
	inline for (std.meta.fields(T)) |field| {
		if (std.mem.eql(u8, field.name, name)) {
			const slot = &@field(target, field.name);
			if (@typeInfo(field.type) == .@"struct") {
				const rest = if (dot) |d| path[d + 1 ..] else return error.UnknownField;
				return setPath(field.type, slot, rest, value);
			}
			if (dot != null) return error.UnknownField;
			slot.* = try parse(field.type, value);
			return;
		}
	}
	return error.UnknownField;
}

fn parse(comptime F: type, value: []const u8) Error!F {
	return switch (@typeInfo(F)) {
		.float => std.fmt.parseFloat(F, value) catch error.InvalidValue,
		.int => std.fmt.parseInt(F, value, 10) catch error.InvalidValue,
		.bool => if (std.mem.eql(u8, value, "true")) true else if (std.mem.eql(u8, value, "false")) false else error.InvalidValue,
		else => error.UnknownField,
	};
}

const testing = std.testing;

const Inner = struct { bilevel: f32 = 0.25, blur: f32 = 0.7 };
const Outer = struct {
	tight_crop: f32 = 0.5,
	max_width: u32 = 1600,
	keep: bool = false,
	profile: Inner = .{},
};

test "top-level and nested fields of each supported type are set" {
	var o: Outer = .{};
	try apply(Outer, &o, "tight_crop=0");
	try apply(Outer, &o, "max_width=900");
	try apply(Outer, &o, "keep=true");
	try apply(Outer, &o, "profile.bilevel=1");
	try testing.expectEqual(@as(f32, 0), o.tight_crop);
	try testing.expectEqual(@as(u32, 900), o.max_width);
	try testing.expect(o.keep);
	try testing.expectEqual(@as(f32, 1), o.profile.bilevel);
	// Untouched fields keep their defaults.
	try testing.expectEqual(@as(f32, 0.7), o.profile.blur);
}

test "unknown paths, bad values and missing '=' are rejected without changes" {
	var o: Outer = .{};
	try testing.expectError(error.UnknownField, apply(Outer, &o, "tight=0"));
	try testing.expectError(error.UnknownField, apply(Outer, &o, "profile.nope=1"));
	try testing.expectError(error.UnknownField, apply(Outer, &o, "tight_crop.x=1"));
	try testing.expectError(error.UnknownField, apply(Outer, &o, "profile=1"));
	try testing.expectError(error.InvalidValue, apply(Outer, &o, "max_width=-3"));
	try testing.expectError(error.InvalidValue, apply(Outer, &o, "keep=maybe"));
	try testing.expectError(error.MissingEquals, apply(Outer, &o, "tight_crop"));
	try testing.expectEqual(Outer{}, o);
}
