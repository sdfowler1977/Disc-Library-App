//! DirectML graph construction for the tile convolution and spatial shuffle.
//! The caller owns command recording, resource binding, and readback.

use core::ffi::{c_char, c_void};
use core::ptr::{null, null_mut};

type Raw = *mut c_void;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);
const IID_DEVICE: Guid = Guid(
    0xa0884f9a,
    0xd2be,
    0x4355,
    [0xaa, 0x5d, 0x59, 0x01, 0x28, 0x1a, 0xd1, 0xd2],
);
const IID_OPERATOR: Guid = Guid(
    0x26caae7a,
    0x3081,
    0x4633,
    [0x95, 0x81, 0x22, 0x6f, 0xbe, 0x57, 0x69, 0x5d],
);
const IID_COMPILED: Guid = Guid(
    0x6b15e56a,
    0xbf5c,
    0x4902,
    [0x92, 0xd8, 0xda, 0x3a, 0x65, 0x0a, 0xfe, 0xa4],
);

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Raw, flags: u32) -> Raw;
    fn GetProcAddress(module: Raw, name: *const u8) -> Raw;
    fn FreeLibrary(module: Raw) -> i32;
}

unsafe fn method<T>(object: Raw, index: usize) -> T {
    // SAFETY: The caller guarantees a live COM interface and an index from its
    // verified vtable layout. The returned function type must match that slot.
    let table = *(object as *const *const *const c_void);
    core::mem::transmute_copy(&*table.add(index))
}

unsafe fn release(object: Raw) {
    if !object.is_null() {
        // SAFETY: Every object passed here is an owned COM interface; Release
        // occupies IUnknown slot two for all of them.
        let call: unsafe extern "system" fn(Raw) -> u32 = method(object, 2);
        call(object);
    }
}

#[repr(C)]
struct BufferTensor {
    data_type: u32,
    flags: u32,
    dimension_count: u32,
    sizes: *const u32,
    strides: *const u32,
    bytes: u64,
    alignment: u32,
}
#[repr(C)]
struct Tensor {
    kind: u32,
    desc: *const c_void,
}
#[repr(C)]
struct Operator {
    kind: u32,
    desc: *const c_void,
}
#[repr(C)]
struct Convolution {
    input: *const Tensor,
    filter: *const Tensor,
    bias: *const Tensor,
    output: *const Tensor,
    mode: u32,
    direction: u32,
    dimension_count: u32,
    strides: *const u32,
    dilations: *const u32,
    start_padding: *const u32,
    end_padding: *const u32,
    output_padding: *const u32,
    group_count: u32,
    activation: *const Operator,
}
#[repr(C)]
struct DepthToSpace {
    input: *const Tensor,
    output: *const Tensor,
    block_size: u32,
}
#[repr(C)]
struct Node {
    kind: u32,
    desc: *const c_void,
}
#[repr(C)]
struct OperatorNode {
    operator: Raw,
    name: *const c_char,
}
#[repr(C)]
struct Edge {
    kind: u32,
    desc: *const c_void,
}
#[repr(C)]
struct InputEdge {
    graph_input: u32,
    to_node: u32,
    to_input: u32,
    name: *const c_char,
}
#[repr(C)]
struct OutputEdge {
    from_node: u32,
    from_output: u32,
    graph_output: u32,
    name: *const c_char,
}
#[repr(C)]
struct IntermediateEdge {
    from_node: u32,
    from_output: u32,
    to_node: u32,
    to_input: u32,
    name: *const c_char,
}
#[repr(C)]
struct Graph {
    input_count: u32,
    output_count: u32,
    node_count: u32,
    nodes: *const Node,
    input_edge_count: u32,
    inputs: *const Edge,
    output_edge_count: u32,
    outputs: *const Edge,
    intermediate_edge_count: u32,
    intermediates: *const Edge,
}

pub(super) struct CompiledGraph {
    pub(super) dml_device: Raw,
    pub(super) compiled: Raw,
    pub(super) input_bytes: u64,
    pub(super) filter_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) filters: Vec<u16>,
    library: Raw,
}

impl Drop for CompiledGraph {
    fn drop(&mut self) {
        // SAFETY: These are owned handles acquired by this module and dropped
        // once, after the compiled operator's dependent device.
        unsafe {
            release(self.compiled);
            release(self.dml_device);
            FreeLibrary(self.library);
        }
    }
}

fn tensor(sizes: &[u32; 4]) -> Result<BufferTensor, String> {
    let elements = sizes
        .iter()
        .try_fold(1_u64, |n, &s| n.checked_mul(u64::from(s)))
        .and_then(|n| n.checked_mul(2))
        .ok_or("tensor size overflow")?;
    Ok(BufferTensor {
        data_type: 2,
        flags: 0,
        dimension_count: 4,
        sizes: sizes.as_ptr(),
        strides: null(),
        bytes: (elements + 3) & !3,
        alignment: 0,
    })
}

/// Compiles a convolution with a fused ReLU, followed by a spatial shuffle
/// that assembles the output at any integer scale of one or greater.
/// `d3d_device` must be a live ID3D12Device on the selected adapter.
pub(super) fn compile(
    d3d_device: Raw,
    width: u32,
    height: u32,
    scale: u32,
) -> Result<CompiledGraph, String> {
    compile_inner(d3d_device, width, height, 1, scale * scale, scale, false)
}

pub(super) fn compile_convolution(
    d3d_device: Raw,
    width: u32,
    height: u32,
    input_channels: u32,
    output_channels: u32,
) -> Result<CompiledGraph, String> {
    compile_inner(
        d3d_device,
        width,
        height,
        input_channels,
        output_channels,
        1,
        true,
    )
}

/// The three bilinear taps that place one sub-pixel phase of a scale-N block.
///
/// The centre of phase `phase` inside its block sits at
/// `((phase + 0.5) / scale) - 0.5` source pixels from the block's lower-left
/// source pixel, which is at most half a pixel away, so exactly two of the
/// three window taps carry non-zero bilinear weights. Scale one keeps the
/// dedicated mild-smoothing kernel; scale two reproduces the historical
/// quarter / three-quarters split bit for bit.
fn subpixel_taps(phase: u32, scale: u32) -> [f32; 3] {
    if scale == 1 {
        return [0.125, 0.75, 0.125];
    }
    let offset = (phase as f32 + 0.5) / scale as f32 - 0.5;
    if offset < 0.0 {
        [-offset, 1.0 + offset, 0.0]
    } else {
        [0.0, 1.0 - offset, offset]
    }
}

fn compile_inner(
    d3d_device: Raw,
    width: u32,
    height: u32,
    input_channels: u32,
    output_channels: u32,
    scale: u32,
    learned: bool,
) -> Result<CompiledGraph, String> {
    if d3d_device.is_null()
        || width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || scale < 1
    {
        return Err("invalid DirectML graph inputs".into());
    }
    let out_width = width.checked_mul(scale).ok_or("output width overflow")?;
    let out_height = height.checked_mul(scale).ok_or("output height overflow")?;
    let channels = output_channels;
    let input_shape = [1, input_channels, height, width];
    let filter_shape = [channels, input_channels, 3, 3];
    let conv_shape = [1, channels, height, width];
    let output_shape = [1, if learned { channels } else { 1 }, out_height, out_width];
    let input_buf = tensor(&input_shape)?;
    let filter_buf = tensor(&filter_shape)?;
    let conv_buf = tensor(&conv_shape)?;
    let output_buf = tensor(&output_shape)?;
    let input = Tensor {
        kind: 1,
        desc: &input_buf as *const _ as _,
    };
    let filter = Tensor {
        kind: 1,
        desc: &filter_buf as *const _ as _,
    };
    let conv_output = Tensor {
        kind: 1,
        desc: &conv_buf as *const _ as _,
    };
    let final_output = Tensor {
        kind: 1,
        desc: &output_buf as *const _ as _,
    };
    let relu_desc = [null::<Tensor>(), null::<Tensor>()];
    let relu = Operator {
        kind: 44,
        desc: relu_desc.as_ptr() as _,
    };
    let strides = [1, 1];
    let padding = [1, 1];
    let zero = [0, 0];
    let conv = Convolution {
        input: &input,
        filter: &filter,
        bias: null(),
        output: &conv_output,
        mode: 1,
        direction: 0,
        dimension_count: 2,
        strides: strides.as_ptr(),
        dilations: strides.as_ptr(),
        start_padding: padding.as_ptr(),
        end_padding: padding.as_ptr(),
        output_padding: zero.as_ptr(),
        group_count: 1,
        activation: if learned { null() } else { &relu },
    };
    let conv_desc = Operator {
        kind: 53,
        desc: &conv as *const _ as _,
    };
    let shuffle = DepthToSpace {
        input: &conv_output,
        output: &final_output,
        block_size: scale,
    };
    let shuffle_desc = Operator {
        kind: 69,
        desc: &shuffle as *const _ as _,
    };

    let name: Vec<u16> = "DirectML.dll\0".encode_utf16().collect();
    // SAFETY: The name is UTF-16 and NUL terminated; SYSTEM32 confines DLL
    // resolution to the operating-system directory.
    let library = unsafe { LoadLibraryExW(name.as_ptr(), null_mut(), 0x800) };
    if library.is_null() {
        return Err("DirectML system library unavailable".into());
    }
    // SAFETY: `library` is a live module handle, and the symbol is NUL terminated.
    let create = unsafe { GetProcAddress(library, b"DMLCreateDevice1\0".as_ptr()) };
    if create.is_null() {
        // SAFETY: `library` is a live module handle acquired above.
        unsafe {
            FreeLibrary(library);
        }
        return Err("DirectML device entry unavailable".into());
    }
    // SAFETY: DirectML.h declares this exact DMLCreateDevice1 ABI.
    let create: unsafe extern "system" fn(Raw, u32, u32, *const Guid, *mut Raw) -> i32 =
        unsafe { core::mem::transmute(create) };
    let mut dml_device = null_mut();
    // SAFETY: The caller supplies a live ID3D12Device and the output pointer is writable.
    let mut hr = unsafe { create(d3d_device, 0, 0x6200, &IID_DEVICE, &mut dml_device) };
    if hr < 0 || dml_device.is_null() {
        // SAFETY: A failed COM creation may still return a partial interface.
        unsafe { release(dml_device) };
        dml_device = null_mut();
        // The convolution graph uses operators available from feature level 1_0.
        // SAFETY: The same live D3D12 device and writable output are used.
        hr = unsafe { create(d3d_device, 0, 0x1000, &IID_DEVICE, &mut dml_device) };
    }
    if hr < 0 || dml_device.is_null() {
        // SAFETY: `library` is owned by this function on this error path.
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("DirectML device creation failed: {hr:#x}"));
    }
    // SAFETY: IDMLDevice1 inherits IDMLDevice; CreateOperator is vtable slot 8.
    let create_op: unsafe extern "system" fn(Raw, *const Operator, *const Guid, *mut Raw) -> i32 =
        unsafe { method(dml_device, 8) };
    let mut conv_op = null_mut();
    // SAFETY: All descriptor pointers remain live throughout CreateOperator.
    let hr = unsafe { create_op(dml_device, &conv_desc, &IID_OPERATOR, &mut conv_op) };
    if hr < 0 || conv_op.is_null() {
        // SAFETY: The device and module are owned here; a non-null partial
        // operator is also released defensively.
        unsafe {
            release(conv_op);
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("DirectML convolution creation failed: {hr:#x}"));
    }
    let mut shuffle_op = null_mut();
    if scale > 1 {
        // SAFETY: The spatial shuffle descriptor and its tensors are live.
        let hr = unsafe { create_op(dml_device, &shuffle_desc, &IID_OPERATOR, &mut shuffle_op) };
        if hr < 0 || shuffle_op.is_null() {
            // SAFETY: These handles are still owned by this function.
            unsafe {
                release(shuffle_op);
                release(conv_op);
                release(dml_device);
                FreeLibrary(library);
            }
            return Err(format!("DirectML spatial shuffle creation failed: {hr:#x}"));
        }
    }
    let node_desc = [
        OperatorNode {
            operator: conv_op,
            name: null(),
        },
        OperatorNode {
            operator: shuffle_op,
            name: null(),
        },
    ];
    let nodes = [
        Node {
            kind: 1,
            desc: &node_desc[0] as *const _ as _,
        },
        Node {
            kind: 1,
            desc: &node_desc[1] as *const _ as _,
        },
    ];
    let input_desc = [
        InputEdge {
            graph_input: 0,
            to_node: 0,
            to_input: 0,
            name: null(),
        },
        InputEdge {
            graph_input: 1,
            to_node: 0,
            to_input: 1,
            name: null(),
        },
    ];
    let inputs = [
        Edge {
            kind: 1,
            desc: &input_desc[0] as *const _ as _,
        },
        Edge {
            kind: 1,
            desc: &input_desc[1] as *const _ as _,
        },
    ];
    let output_desc = OutputEdge {
        from_node: if scale > 1 { 1 } else { 0 },
        from_output: 0,
        graph_output: 0,
        name: null(),
    };
    let outputs = [Edge {
        kind: 2,
        desc: &output_desc as *const _ as _,
    }];
    let middle_desc = IntermediateEdge {
        from_node: 0,
        from_output: 0,
        to_node: 1,
        to_input: 0,
        name: null(),
    };
    let middle = [Edge {
        kind: 3,
        desc: &middle_desc as *const _ as _,
    }];
    let graph = Graph {
        input_count: 2,
        output_count: 1,
        node_count: if scale > 1 { 2 } else { 1 },
        nodes: nodes.as_ptr(),
        input_edge_count: 2,
        inputs: inputs.as_ptr(),
        output_edge_count: 1,
        outputs: outputs.as_ptr(),
        intermediate_edge_count: u32::from(scale > 1),
        intermediates: if scale > 1 { middle.as_ptr() } else { null() },
    };
    let compile_graph: unsafe extern "system" fn(
        Raw,
        *const Graph,
        u32,
        *const Guid,
        *mut Raw,
    ) -> i32 = unsafe { method(dml_device, 17) }; // SAFETY: IDMLDevice1::CompileGraph is slot 17.
    let mut compiled = null_mut();
    // SAFETY: All graph nodes, edges, operators, and descriptors remain live
    // until CompileGraph returns. The result pointer is writable.
    let hr = unsafe { compile_graph(dml_device, &graph, 1, &IID_COMPILED, &mut compiled) };
    // SAFETY: CompileGraph has finished reading the operator graph.
    unsafe {
        release(shuffle_op);
        release(conv_op);
    }
    if hr < 0 || compiled.is_null() {
        // SAFETY: The compiled operator, device, and module are still owned.
        unsafe {
            release(compiled);
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("DirectML graph compilation failed: {hr:#x}"));
    }
    let mut filters = Vec::new();
    if !learned {
        for phase in 0..channels {
            let x = phase % scale;
            let y = phase / scale;
            let horizontal = subpixel_taps(x, scale);
            let vertical = subpixel_taps(y, scale);
            for row in vertical {
                for col in horizontal {
                    filters.push(super::half::to_f16(row * col));
                }
            }
        }
    }
    Ok(CompiledGraph {
        dml_device,
        compiled,
        input_bytes: input_buf.bytes,
        filter_bytes: filter_buf.bytes,
        output_bytes: output_buf.bytes,
        filters,
        library,
    })
}

#[cfg(test)]
mod tests {
    use super::subpixel_taps;

    /// Scale one keeps the dedicated mild-smoothing kernel.
    #[test]
    fn scale_one_taps_are_the_smoothing_kernel() {
        assert_eq!(subpixel_taps(0, 1), [0.125, 0.75, 0.125]);
    }

    /// Scale two reproduces the historical quarter / three-quarters split bit
    /// for bit, which the device impulse probe measures.
    #[test]
    fn scale_two_taps_match_the_historical_split_exactly() {
        assert_eq!(subpixel_taps(0, 2), [0.25, 0.75, 0.0]);
        assert_eq!(subpixel_taps(1, 2), [0.0, 0.75, 0.25]);
    }

    /// Every scale places each sub-pixel phase with exact bilinear weights:
    /// three non-negative taps summing to one, with at most two non-zero.
    #[test]
    fn every_scale_places_each_phase_with_exact_bilinear_weights() {
        for scale in 1..=8u32 {
            for phase in 0..scale {
                let taps = subpixel_taps(phase, scale);
                let sum: f32 = taps.iter().sum();
                assert!((sum - 1.0).abs() < 1e-6, "scale {scale} phase {phase} sum {sum}");
                assert!(taps.iter().all(|w| *w >= 0.0), "scale {scale} phase {phase}");
                let nonzero = taps.iter().filter(|w| **w > 0.0).count();
                assert!(nonzero <= 2, "scale {scale} phase {phase} has {nonzero} taps");
            }
        }
    }

    /// A larger scale splits a phase across two neighbouring source pixels in
    /// proportion to the sub-pixel offset, never across three.
    #[test]
    fn scale_three_phases_are_exact_thirds() {
        // Phase 0 sits one third of a pixel below the block's source pixel.
        let low = subpixel_taps(0, 3);
        assert!((low[0] - 1.0 / 3.0).abs() < 1e-6);
        assert!((low[1] - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(low[2], 0.0);
        // Phase 1 sits exactly on its source pixel.
        assert_eq!(subpixel_taps(1, 3), [0.0, 1.0, 0.0]);
        // Phase 2 sits two thirds of a pixel above it.
        let high = subpixel_taps(2, 3);
        assert_eq!(high[0], 0.0);
        assert!((high[1] - 2.0 / 3.0).abs() < 1e-6);
        assert!((high[2] - 1.0 / 3.0).abs() < 1e-6);
    }
}
