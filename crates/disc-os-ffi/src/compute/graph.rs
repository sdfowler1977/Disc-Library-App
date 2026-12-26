//! DirectML graph construction for the tile convolution and spatial shuffle.
//! The caller owns command recording, resource binding, and readback.

use super::interpolation::phase_weights;
use core::ffi::{c_char, c_void};
use core::ptr::{null, null_mut};

type Raw = *mut c_void;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);
const IID_DEVICE: Guid = Guid(
    0x6dbd6437,
    0x96fd,
    0x423f,
    [0xa9, 0x8c, 0xae, 0x5e, 0x7c, 0x2a, 0x57, 0x3f],
);
const IID_GRAPH_DEVICE: Guid = Guid(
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
struct ParameterizedRelu {
    input: *const Tensor,
    slope: *const Tensor,
    output: *const Tensor,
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

pub(super) struct ModelWeightSlice {
    pub(super) graph_input: usize,
    pub(super) offset_bytes: u64,
    pub(super) size_bytes: u64,
}

pub(super) struct CompiledModelGraph {
    pub(super) dml_device: Raw,
    pub(super) compiled: Raw,
    pub(super) input_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) total_graph_inputs: usize,
    pub(super) weights_blob: Vec<u16>,
    pub(super) weight_slices: Vec<ModelWeightSlice>,
    library: Raw,
}

impl Drop for CompiledModelGraph {
    fn drop(&mut self) {
        unsafe {
            release(self.compiled);
            release(self.dml_device);
            FreeLibrary(self.library);
        }
    }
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

/// Compiles denoise with a fused ReLU or signed bicubic phases followed by spatial shuffle.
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
        || !matches!(scale, 1 | 2)
    {
        return Err("invalid DirectML graph inputs".into());
    }
    let out_width = width.checked_mul(scale).ok_or("output width overflow")?;
    let out_height = height.checked_mul(scale).ok_or("output height overflow")?;
    let channels = output_channels;
    let input_shape = [1, input_channels, height, width];
    let kernel = if !learned && scale == 2 { 5 } else { 3 };
    let filter_shape = [channels, input_channels, kernel, kernel];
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
    let padding = [kernel / 2, kernel / 2];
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
        activation: if learned || scale == 2 { null() } else { &relu },
    };
    let conv_desc = Operator {
        kind: 53,
        desc: &conv as *const _ as _,
    };
    let shuffle = DepthToSpace {
        input: &conv_output,
        output: &final_output,
        block_size: 2,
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
        // Graph compilation requires at least feature level 2.1.
        // SAFETY: The same live D3D12 device and writable output are used.
        hr = unsafe { create(d3d_device, 0, 0x2100, &IID_DEVICE, &mut dml_device) };
    }
    if hr < 0 || dml_device.is_null() {
        // SAFETY: `library` is owned by this function on this error path.
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("DirectML device creation failed: {hr:#x}"));
    }
    // SAFETY: The base device owns a live IUnknown interface. QueryInterface
    // supplies an independent reference only if graph compilation is supported.
    let base = dml_device;
    let query: unsafe extern "system" fn(Raw, *const Guid, *mut Raw) -> i32 =
        unsafe { method(base, 0) };
    dml_device = null_mut();
    let hr = unsafe { query(base, &IID_GRAPH_DEVICE, &mut dml_device) };
    unsafe { release(base) };
    if hr < 0 || dml_device.is_null() {
        // SAFETY: No graph interface escapes this failure path.
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("DirectML graph interface unavailable: {hr:#x}"));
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
    if scale == 2 {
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
        from_node: if scale == 2 { 1 } else { 0 },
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
        node_count: if scale == 2 { 2 } else { 1 },
        nodes: nodes.as_ptr(),
        input_edge_count: 2,
        inputs: inputs.as_ptr(),
        output_edge_count: 1,
        outputs: outputs.as_ptr(),
        intermediate_edge_count: u32::from(scale == 2),
        intermediates: if scale == 2 { middle.as_ptr() } else { null() },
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
            let horizontal = phase_weights(x, scale);
            let vertical = phase_weights(y, scale);
            for row in vertical {
                for &col in &horizontal {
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

fn tensor_flagged(sizes: &[u32; 4], strides: Option<&[u32; 4]>, flags: u32) -> Result<BufferTensor, String> {
    let elements = match strides {
        Some([0, 1, 0, 0]) => u64::from(sizes[1]),
        Some([0, 0, 0, 0]) => 1u64,
        _ => sizes
            .iter()
            .try_fold(1_u64, |n, &s| n.checked_mul(u64::from(s)))
            .ok_or("tensor size overflow")?,
    };
    let bytes = elements
        .checked_mul(2)
        .ok_or("tensor byte overflow")?;
    Ok(BufferTensor {
        data_type: 2, // DML_TENSOR_DATA_TYPE_FLOAT16
        flags,
        dimension_count: 4,
        sizes: sizes.as_ptr(),
        strides: strides.map_or(null(), |s| s.as_ptr()),
        bytes: (bytes + 3) & !3,
        alignment: 0,
    })
}

/// Compiles an entire multi-layer 3x3 Conv2d + Bias + PReLU neural SR model
/// into one fused DirectML graph (`IDMLCompiledOperator`). All static weights,
/// biases, and PReLU slopes are flagged `DML_TENSOR_FLAG_OWNED_BY_DML` so
/// DirectML packs them into its persistent GPU buffer once during init.
pub(super) fn compile_model(
    d3d_device: Raw,
    width: u32,
    height: u32,
    layers: &[super::ModelLayer<'_>],
) -> Result<CompiledModelGraph, String> {
    if d3d_device.is_null() || width == 0 || height == 0 || layers.is_empty() {
        return Err("invalid DirectML model graph inputs".into());
    }
    let name: Vec<u16> = "DirectML.dll\0".encode_utf16().collect();
    let library = unsafe { LoadLibraryExW(name.as_ptr(), null_mut(), 0x800) };
    if library.is_null() {
        return Err("GPU compute system library unavailable".into());
    }
    let create = unsafe { GetProcAddress(library, b"DMLCreateDevice1\0".as_ptr()) };
    if create.is_null() {
        unsafe { FreeLibrary(library) };
        return Err("GPU compute device entry unavailable".into());
    }
    let create: unsafe extern "system" fn(Raw, u32, u32, *const Guid, *mut Raw) -> i32 =
        unsafe { core::mem::transmute(create) };
    let mut dml_device = null_mut();
    let mut hr = unsafe { create(d3d_device, 0, 0x6200, &IID_DEVICE, &mut dml_device) };
    if hr < 0 || dml_device.is_null() {
        unsafe { release(dml_device) };
        dml_device = null_mut();
        hr = unsafe { create(d3d_device, 0, 0x2100, &IID_DEVICE, &mut dml_device) };
    }
    if hr < 0 || dml_device.is_null() {
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("GPU compute device creation failed: {hr:#x}"));
    }
    let base = dml_device;
    let query: unsafe extern "system" fn(Raw, *const Guid, *mut Raw) -> i32 =
        unsafe { method(base, 0) };
    dml_device = null_mut();
    let hr = unsafe { query(base, &IID_GRAPH_DEVICE, &mut dml_device) };
    unsafe { release(base) };
    if hr < 0 || dml_device.is_null() {
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("GPU compute graph interface unavailable: {hr:#x}"));
    }

    let create_op: unsafe extern "system" fn(Raw, *const Operator, *const Guid, *mut Raw) -> i32 =
        unsafe { method(dml_device, 8) };

    let mut ops: Vec<Raw> = Vec::new();
    let mut input_edges: Vec<InputEdge> = Vec::new();
    let mut inter_edges: Vec<IntermediateEdge> = Vec::new();
    let mut weights_blob: Vec<u16> = Vec::new();
    let mut weight_slices: Vec<ModelWeightSlice> = Vec::new();

    let push_weight_f16 = |blob: &mut Vec<u16>,
                           slices: &mut Vec<ModelWeightSlice>,
                           graph_input: usize,
                           values: &[f32],
                           expected_bytes: u64|
     -> Result<(), String> {
        // Align each static tensor slice to 256 bytes (128 u16s) for D3D12 offsets.
        while (blob.len() * 2) % 256 != 0 {
            blob.push(0);
        }
        let offset_bytes = (blob.len() * 2) as u64;
        for &v in values {
            blob.push(super::npu_tiles::half_finite(v)?);
        }
        while ((blob.len() * 2) as u64 - offset_bytes) < expected_bytes {
            blob.push(0);
        }
        slices.push(ModelWeightSlice {
            graph_input,
            offset_bytes,
            size_bytes: expected_bytes,
        });
        Ok(())
    };

    let mut next_graph_input = 1usize; // 0 = frame input
    let mut prev_node: Option<u32> = None;
    let in_c0 = u32::try_from(layers[0].in_channels).map_err(|_| "channels overflow")?;
    let input_bytes = tensor_flagged(&[1, in_c0, height, width], None, 0)?.bytes;
    let mut output_bytes = 0u64;

    let build_res = (|| -> Result<(), String> {
        let strides = [1u32, 1];
        let padding = [1u32, 1];
        let zero = [0u32, 0];
        let slope_strides = [0u32, 1, 0, 0];

        for layer in layers {
            let in_c = u32::try_from(layer.in_channels).map_err(|_| "channels overflow")?;
            let out_c = u32::try_from(layer.out_channels).map_err(|_| "channels overflow")?;

            let in_shape = [1, in_c, height, width];
            let filt_shape = [out_c, in_c, 3, 3];
            let bias_shape = [1, out_c, 1, 1];
            let out_shape = [1, out_c, height, width];

            let in_buf = tensor_flagged(&in_shape, None, 0)?;
            let filt_buf = tensor_flagged(&filt_shape, None, 1)?; // OWNED_BY_DML
            let bias_buf = tensor_flagged(&bias_shape, None, 1)?; // OWNED_BY_DML
            let out_buf = tensor_flagged(&out_shape, None, 0)?;
            output_bytes = out_buf.bytes;

            let in_t = Tensor { kind: 1, desc: &in_buf as *const _ as _ };
            let filt_t = Tensor { kind: 1, desc: &filt_buf as *const _ as _ };
            let bias_t = Tensor { kind: 1, desc: &bias_buf as *const _ as _ };
            let out_t = Tensor { kind: 1, desc: &out_buf as *const _ as _ };

            let conv = Convolution {
                input: &in_t,
                filter: &filt_t,
                bias: &bias_t,
                output: &out_t,
                mode: 1,
                direction: 0,
                dimension_count: 2,
                strides: strides.as_ptr(),
                dilations: strides.as_ptr(),
                start_padding: padding.as_ptr(),
                end_padding: padding.as_ptr(),
                output_padding: zero.as_ptr(),
                group_count: 1,
                activation: null(),
            };
            let conv_desc = Operator { kind: 53, desc: &conv as *const _ as _ };
            let mut conv_op = null_mut();
            let hr = unsafe { create_op(dml_device, &conv_desc, &IID_OPERATOR, &mut conv_op) };
            if hr < 0 || conv_op.is_null() {
                unsafe { release(conv_op) };
                return Err(format!("DirectML model Conv2d creation failed: {hr:#x}"));
            }
            let conv_node = ops.len() as u32;
            ops.push(conv_op);

            if let Some(prev) = prev_node {
                inter_edges.push(IntermediateEdge {
                    from_node: prev,
                    from_output: 0,
                    to_node: conv_node,
                    to_input: 0,
                    name: null(),
                });
            } else {
                input_edges.push(InputEdge {
                    graph_input: 0,
                    to_node: conv_node,
                    to_input: 0,
                    name: null(),
                });
            }

            let w_input = next_graph_input;
            next_graph_input += 1;
            push_weight_f16(&mut weights_blob, &mut weight_slices, w_input, layer.weights, filt_buf.bytes)?;
            input_edges.push(InputEdge {
                graph_input: w_input as u32,
                to_node: conv_node,
                to_input: 1,
                name: null(),
            });

            let b_input = next_graph_input;
            next_graph_input += 1;
            push_weight_f16(&mut weights_blob, &mut weight_slices, b_input, layer.bias, bias_buf.bytes)?;
            input_edges.push(InputEdge {
                graph_input: b_input as u32,
                to_node: conv_node,
                to_input: 2,
                name: null(),
            });

            prev_node = Some(conv_node);

            if let Some(alpha) = layer.prelu {
                let slope_vals: Vec<f32> = if alpha.len() == 1 {
                    vec![alpha[0]; layer.out_channels]
                } else {
                    alpha.to_vec()
                };
                let prelu_in_buf = tensor_flagged(&out_shape, None, 0)?;
                let slope_buf = tensor_flagged(&out_shape, Some(&slope_strides), 1)?; // OWNED_BY_DML
                let prelu_out_buf = tensor_flagged(&out_shape, None, 0)?;

                let prelu_in_t = Tensor { kind: 1, desc: &prelu_in_buf as *const _ as _ };
                let slope_t = Tensor { kind: 1, desc: &slope_buf as *const _ as _ };
                let prelu_out_t = Tensor { kind: 1, desc: &prelu_out_buf as *const _ as _ };

                let prelu = ParameterizedRelu {
                    input: &prelu_in_t,
                    slope: &slope_t,
                    output: &prelu_out_t,
                };
                let prelu_desc = Operator { kind: 42, desc: &prelu as *const _ as _ };
                let mut prelu_op = null_mut();
                let hr = unsafe { create_op(dml_device, &prelu_desc, &IID_OPERATOR, &mut prelu_op) };
                if hr < 0 || prelu_op.is_null() {
                    unsafe { release(prelu_op) };
                    return Err(format!("DirectML model PReLU creation failed: {hr:#x}"));
                }
                let prelu_node = ops.len() as u32;
                ops.push(prelu_op);

                inter_edges.push(IntermediateEdge {
                    from_node: conv_node,
                    from_output: 0,
                    to_node: prelu_node,
                    to_input: 0,
                    name: null(),
                });
                let a_input = next_graph_input;
                next_graph_input += 1;
                push_weight_f16(&mut weights_blob, &mut weight_slices, a_input, &slope_vals, slope_buf.bytes)?;
                input_edges.push(InputEdge {
                    graph_input: a_input as u32,
                    to_node: prelu_node,
                    to_input: 1,
                    name: null(),
                });
                prev_node = Some(prelu_node);
            }
        }
        Ok(())
    })();

    if let Err(err) = build_res {
        unsafe {
            for op in ops {
                release(op);
            }
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(err);
    }

    let node_descs: Vec<OperatorNode> = ops
        .iter()
        .map(|&operator| OperatorNode { operator, name: null() })
        .collect();
    let nodes: Vec<Node> = node_descs
        .iter()
        .map(|desc| Node { kind: 1, desc: desc as *const _ as _ })
        .collect();
    let inputs: Vec<Edge> = input_edges
        .iter()
        .map(|desc| Edge { kind: 1, desc: desc as *const _ as _ })
        .collect();
    let intermediates: Vec<Edge> = inter_edges
        .iter()
        .map(|desc| Edge { kind: 3, desc: desc as *const _ as _ })
        .collect();
    let output_desc = OutputEdge {
        from_node: prev_node.unwrap_or(0),
        from_output: 0,
        graph_output: 0,
        name: null(),
    };
    let outputs = [Edge { kind: 2, desc: &output_desc as *const _ as _ }];

    let graph = Graph {
        input_count: next_graph_input as u32,
        output_count: 1,
        node_count: nodes.len() as u32,
        nodes: nodes.as_ptr(),
        input_edge_count: inputs.len() as u32,
        inputs: inputs.as_ptr(),
        output_edge_count: 1,
        outputs: outputs.as_ptr(),
        intermediate_edge_count: intermediates.len() as u32,
        intermediates: if intermediates.is_empty() { null() } else { intermediates.as_ptr() },
    };

    let compile_graph: unsafe extern "system" fn(Raw, *const Graph, u32, *const Guid, *mut Raw) -> i32 =
        unsafe { method(dml_device, 17) };
    let mut compiled = null_mut();
    // DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION (0x4) | NONE (0x0) -> 0x4, fallback 0x1.
    let mut hr = unsafe { compile_graph(dml_device, &graph, 0x4, &IID_COMPILED, &mut compiled) };
    if hr < 0 || compiled.is_null() {
        unsafe { release(compiled) };
        compiled = null_mut();
        hr = unsafe { compile_graph(dml_device, &graph, 1, &IID_COMPILED, &mut compiled) };
    }
    unsafe {
        for op in ops {
            release(op);
        }
    }
    if hr < 0 || compiled.is_null() {
        unsafe {
            release(compiled);
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("DirectML fused model compilation failed: {hr:#x}"));
    }

    Ok(CompiledModelGraph {
        dml_device,
        compiled,
        input_bytes,
        output_bytes,
        total_graph_inputs: next_graph_input,
        weights_blob,
        weight_slices,
        library,
    })
}

#[repr(C)]
struct ElementWiseBinary {
    a: *const Tensor,
    b: *const Tensor,
    output: *const Tensor,
}

/// Compiled GPU float32 per-pixel blend graph: `out = A + (B - A) * W`.
/// Runs at full 24-bit mantissa float32 precision so 16-bit RGBA samples suffer
/// zero half-precision quantization loss.
pub(super) struct CompiledBlendGraph {
    pub(super) dml_device: Raw,
    pub(super) compiled: Raw,
    pub(super) rgba_bytes: u64,
    pub(super) weight_bytes: u64,
    library: Raw,
}

impl Drop for CompiledBlendGraph {
    fn drop(&mut self) {
        unsafe {
            release(self.compiled);
            release(self.dml_device);
            FreeLibrary(self.library);
        }
    }
}

fn tensor_f32(sizes: &[u32; 4], strides: Option<&[u32; 4]>) -> Result<BufferTensor, String> {
    let elements = match strides {
        Some([0, 0, 1, 0]) => u64::from(sizes[2]),
        _ => sizes
            .iter()
            .try_fold(1_u64, |n, &s| n.checked_mul(u64::from(s)))
            .ok_or("f32 tensor size overflow")?,
    };
    let bytes = elements.checked_mul(4).ok_or("f32 tensor byte overflow")?;
    Ok(BufferTensor {
        data_type: 1, // DML_TENSOR_DATA_TYPE_FLOAT32
        flags: 0,
        dimension_count: 4,
        sizes: sizes.as_ptr(),
        strides: strides.map_or(null(), |s| s.as_ptr()),
        bytes: (bytes + 3) & !3,
        alignment: 0,
    })
}

/// Compile a 3-node GPU compute float32 graph computing `out = A + (B - A) * W`
/// over `pixels` RGBA16 pixels with per-pixel weights `W` broadcast across RGBA.
pub(super) fn compile_blend(d3d_device: Raw, pixels: u32) -> Result<CompiledBlendGraph, String> {
    if d3d_device.is_null() || pixels == 0 {
        return Err("invalid GPU compute blend graph inputs".into());
    }
    let rgba_shape = [1u32, 1, pixels, 4];
    let weight_strides = [0u32, 0, 1, 0];
    let rgba_buf = tensor_f32(&rgba_shape, None)?;
    let weight_buf = tensor_f32(&rgba_shape, Some(&weight_strides))?;
    let rgba_t = Tensor {
        kind: 1,
        desc: &rgba_buf as *const _ as _,
    };
    let weight_t = Tensor {
        kind: 1,
        desc: &weight_buf as *const _ as _,
    };

    let sub_desc_body = ElementWiseBinary {
        a: &rgba_t,
        b: &rgba_t,
        output: &rgba_t,
    };
    let mul_desc_body = ElementWiseBinary {
        a: &rgba_t,
        b: &weight_t,
        output: &rgba_t,
    };
    let add_desc_body = ElementWiseBinary {
        a: &rgba_t,
        b: &rgba_t,
        output: &rgba_t,
    };
    let sub_op_desc = Operator {
        kind: 30, // DML_OPERATOR_ELEMENT_WISE_SUBTRACT
        desc: &sub_desc_body as *const _ as _,
    };
    let mul_op_desc = Operator {
        kind: 24, // DML_OPERATOR_ELEMENT_WISE_MULTIPLY
        desc: &mul_desc_body as *const _ as _,
    };
    let add_op_desc = Operator {
        kind: 4, // DML_OPERATOR_ELEMENT_WISE_ADD
        desc: &add_desc_body as *const _ as _,
    };

    let name: Vec<u16> = "DirectML.dll\0".encode_utf16().collect();
    let library = unsafe { LoadLibraryExW(name.as_ptr(), null_mut(), 0x800) };
    if library.is_null() {
        return Err("GPU compute system library unavailable".into());
    }
    let create = unsafe { GetProcAddress(library, b"DMLCreateDevice1\0".as_ptr()) };
    if create.is_null() {
        unsafe { FreeLibrary(library) };
        return Err("GPU compute device entry unavailable".into());
    }
    let create: unsafe extern "system" fn(Raw, u32, u32, *const Guid, *mut Raw) -> i32 =
        unsafe { core::mem::transmute(create) };
    let mut dml_device = null_mut();
    let mut hr = unsafe { create(d3d_device, 0, 0x6200, &IID_DEVICE, &mut dml_device) };
    if hr < 0 || dml_device.is_null() {
        unsafe { release(dml_device) };
        dml_device = null_mut();
        hr = unsafe { create(d3d_device, 0, 0x2100, &IID_DEVICE, &mut dml_device) };
    }
    if hr < 0 || dml_device.is_null() {
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("GPU compute device creation failed: {hr:#x}"));
    }
    let base = dml_device;
    let query: unsafe extern "system" fn(Raw, *const Guid, *mut Raw) -> i32 =
        unsafe { method(base, 0) };
    dml_device = null_mut();
    let hr = unsafe { query(base, &IID_GRAPH_DEVICE, &mut dml_device) };
    unsafe { release(base) };
    if hr < 0 || dml_device.is_null() {
        unsafe {
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("GPU compute graph interface unavailable: {hr:#x}"));
    }
    let create_op: unsafe extern "system" fn(Raw, *const Operator, *const Guid, *mut Raw) -> i32 =
        unsafe { method(dml_device, 8) };
    let mut sub_op = null_mut();
    let mut mul_op = null_mut();
    let mut add_op = null_mut();
    let hr_sub = unsafe { create_op(dml_device, &sub_op_desc, &IID_OPERATOR, &mut sub_op) };
    let hr_mul = if hr_sub >= 0 && !sub_op.is_null() {
        unsafe { create_op(dml_device, &mul_op_desc, &IID_OPERATOR, &mut mul_op) }
    } else {
        hr_sub
    };
    let hr_add = if hr_mul >= 0 && !mul_op.is_null() {
        unsafe { create_op(dml_device, &add_op_desc, &IID_OPERATOR, &mut add_op) }
    } else {
        hr_mul
    };
    if hr_sub < 0 || hr_mul < 0 || hr_add < 0 || sub_op.is_null() || mul_op.is_null() || add_op.is_null() {
        unsafe {
            release(add_op);
            release(mul_op);
            release(sub_op);
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("GPU compute blend operator creation failed: {hr_add:#x}"));
    }

    let node_desc = [
        OperatorNode { operator: sub_op, name: null() }, // 0: B - A
        OperatorNode { operator: mul_op, name: null() }, // 1: (B - A) * W
        OperatorNode { operator: add_op, name: null() }, // 2: A + delta
    ];
    let nodes = [
        Node { kind: 1, desc: &node_desc[0] as *const _ as _ },
        Node { kind: 1, desc: &node_desc[1] as *const _ as _ },
        Node { kind: 1, desc: &node_desc[2] as *const _ as _ },
    ];
    // Graph inputs: 0 = A, 1 = B, 2 = W
    let input_desc = [
        InputEdge { graph_input: 1, to_node: 0, to_input: 0, name: null() }, // B -> sub.A
        InputEdge { graph_input: 0, to_node: 0, to_input: 1, name: null() }, // A -> sub.B
        InputEdge { graph_input: 2, to_node: 1, to_input: 1, name: null() }, // W -> mul.B
        InputEdge { graph_input: 0, to_node: 2, to_input: 0, name: null() }, // A -> add.A
    ];
    let inputs = [
        Edge { kind: 1, desc: &input_desc[0] as *const _ as _ },
        Edge { kind: 1, desc: &input_desc[1] as *const _ as _ },
        Edge { kind: 1, desc: &input_desc[2] as *const _ as _ },
        Edge { kind: 1, desc: &input_desc[3] as *const _ as _ },
    ];
    let inter_desc = [
        IntermediateEdge { from_node: 0, from_output: 0, to_node: 1, to_input: 0, name: null() },
        IntermediateEdge { from_node: 1, from_output: 0, to_node: 2, to_input: 1, name: null() },
    ];
    let intermediates = [
        Edge { kind: 3, desc: &inter_desc[0] as *const _ as _ },
        Edge { kind: 3, desc: &inter_desc[1] as *const _ as _ },
    ];
    let output_desc = OutputEdge {
        from_node: 2,
        from_output: 0,
        graph_output: 0,
        name: null(),
    };
    let outputs = [Edge { kind: 2, desc: &output_desc as *const _ as _ }];

    let graph = Graph {
        input_count: 3,
        output_count: 1,
        node_count: 3,
        nodes: nodes.as_ptr(),
        input_edge_count: 4,
        inputs: inputs.as_ptr(),
        output_edge_count: 1,
        outputs: outputs.as_ptr(),
        intermediate_edge_count: 2,
        intermediates: intermediates.as_ptr(),
    };
    let compile_graph: unsafe extern "system" fn(
        Raw,
        *const Graph,
        u32,
        *const Guid,
        *mut Raw,
    ) -> i32 = unsafe { method(dml_device, 17) };
    let mut compiled = null_mut();
    let hr = unsafe { compile_graph(dml_device, &graph, 0, &IID_COMPILED, &mut compiled) };
    unsafe {
        release(add_op);
        release(mul_op);
        release(sub_op);
    }
    if hr < 0 || compiled.is_null() {
        unsafe {
            release(compiled);
            release(dml_device);
            FreeLibrary(library);
        }
        return Err(format!("GPU compute blend graph compilation failed: {hr:#x}"));
    }
    Ok(CompiledBlendGraph {
        dml_device,
        compiled,
        rgba_bytes: rgba_buf.bytes,
        weight_bytes: weight_buf.bytes,
        library,
    })
}
