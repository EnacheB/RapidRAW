//! Rewrites the NIND denoise model when it loads, so ONNX Runtime runs it fast.
//!
//! - Every ConvTranspose becomes an ordinary Conv, which gives the same result:
//!   ONNX Runtime's WebGPU ConvTranspose has no tiled matrix-multiply path and
//!   ran this model about 5x slower than the same maths as Conv.
//!   A stride-1 ConvTranspose is a Conv with the kernel flipped, input and
//!   output channels swapped and padding `k - 1 - p`. A stride-2, 2x2
//!   ConvTranspose is a 1x1 Conv to four times the channels followed by
//!   DepthToSpace.
//! - The final crop, a Pad with negative pads, becomes a Slice.
//! - With `half`, weights and activations are float16 behind a float32
//!   input and output.
//!
//! The model is a pinned download, so anything this rewrite doesn't expect is
//! an error, not a fallback.
//!
//! The rewrite works on the protobuf wire format directly. It decodes only the
//! fields it changes and copies everything else through.

use anyhow::{Context, Result, anyhow, bail, ensure};
use half::f16;
use std::collections::{HashMap, HashSet};

const MODEL_GRAPH: u32 = 7;

const GRAPH_NODE: u32 = 1;
const GRAPH_INITIALIZER: u32 = 5;
const GRAPH_INPUT: u32 = 11;
const GRAPH_OUTPUT: u32 = 12;
const GRAPH_VALUE_INFO: u32 = 13;

const NODE_INPUT: u32 = 1;
const NODE_OUTPUT: u32 = 2;
const NODE_NAME: u32 = 3;
const NODE_OP_TYPE: u32 = 4;
const NODE_ATTRIBUTE: u32 = 5;
const NODE_DOMAIN: u32 = 7;

const ATTR_NAME: u32 = 1;
const ATTR_INT: u32 = 3;
const ATTR_STRING: u32 = 4;
const ATTR_INTS: u32 = 8;
const ATTR_TYPE: u32 = 20;
const ATTR_TYPE_INT: i64 = 2;
const ATTR_TYPE_STRING: i64 = 3;
const ATTR_TYPE_INTS: i64 = 7;

const TENSOR_DIMS: u32 = 1;
const TENSOR_DATA_TYPE: u32 = 2;
const TENSOR_NAME: u32 = 8;
const TENSOR_RAW_DATA: u32 = 9;
const TENSOR_DOC_STRING: u32 = 12;
const TENSOR_DATA_LOCATION: u32 = 14;
const FLOAT: i64 = 1;
const INT64: i64 = 7;
const FLOAT16: i64 = 10;

const VALUE_INFO_NAME: u32 = 1;
const VALUE_INFO_TYPE: u32 = 2;
const TYPE_TENSOR: u32 = 1;
const TENSOR_TYPE_ELEM_TYPE: u32 = 1;

pub fn prepare_denoise_model(model: &[u8], half: bool) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(model.len());
    for field in fields(model) {
        let field = field?;
        if field.number == MODEL_GRAPH {
            put_bytes(&mut out, MODEL_GRAPH, &rewrite_graph(field.bytes()?, half)?);
        } else {
            out.extend_from_slice(field.raw);
        }
    }
    Ok(out)
}

fn rewrite_graph(graph: &[u8], half: bool) -> Result<Vec<u8>> {
    let mut nodes = Vec::new();
    let mut weights = HashMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut kept = Vec::new();
    for field in fields(graph) {
        let field = field?;
        match field.number {
            GRAPH_NODE => nodes.push(Node::parse(field.bytes()?)?),
            GRAPH_INITIALIZER => {
                let tensor = Initializer::parse(field.bytes()?)?;
                weights.insert(tensor.name.clone(), tensor);
            }
            GRAPH_INPUT => {
                inputs.push(value_info_name(field.bytes()?)?);
                kept.extend_from_slice(field.raw);
            }
            GRAPH_OUTPUT => outputs.push(value_info_name(field.bytes()?)?),
            // Shapes and types of intermediate values; stale after the rewrite.
            GRAPH_VALUE_INFO => {}
            _ => kept.extend_from_slice(field.raw),
        }
    }
    let [input] = &inputs[..] else {
        bail!("expected one graph input, found {inputs:?}");
    };
    let [output] = &outputs[..] else {
        bail!("expected one graph output, found {outputs:?}");
    };

    let mut rewritten = Vec::with_capacity(nodes.len() + 16);
    let mut added = Vec::new();
    for node in nodes {
        match node.op_type.as_str() {
            "ConvTranspose" => {
                rewritten.extend(conv_transpose_as_conv(node, &weights, &mut added)?)
            }
            "Pad" if node.outputs.iter().any(|o| o == output) => {
                rewritten.push(crop_as_slice(node, &weights, &mut added)?)
            }
            _ => rewritten.push(node),
        }
    }
    weights.extend(added.into_iter().map(|t| (t.name.clone(), t)));

    if half {
        let input_half = format!("{input}_half");
        let output_half = format!("{output}_half");
        for node in &mut rewritten {
            for name in node.inputs.iter_mut().filter(|name| *name == input) {
                name.clone_from(&input_half);
            }
            for name in node.outputs.iter_mut().filter(|name| *name == output) {
                name.clone_from(&output_half);
            }
        }
        rewritten.insert(0, cast(input, &input_half, FLOAT16));
        rewritten.push(cast(&output_half, output, FLOAT));
        for tensor in weights.values_mut().filter(|t| t.data_type == FLOAT) {
            let values = tensor.floats()?;
            tensor.raw_data = values
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                .collect();
            tensor.data_type = FLOAT16;
        }
    }

    let used: HashSet<&str> = rewritten
        .iter()
        .flat_map(|node| node.inputs.iter().map(String::as_str))
        .collect();
    let mut out = Vec::with_capacity(graph.len());
    for node in &rewritten {
        put_bytes(&mut out, GRAPH_NODE, &node.encode());
    }
    out.extend_from_slice(&kept);
    let mut names: Vec<&String> = weights
        .keys()
        .filter(|n| used.contains(n.as_str()))
        .collect();
    names.sort();
    for name in names {
        put_bytes(&mut out, GRAPH_INITIALIZER, &weights[name].encode());
    }
    // The crop changes the output's size, so the output declares its type only.
    let mut tensor_type = Vec::new();
    put_int(&mut tensor_type, TENSOR_TYPE_ELEM_TYPE, FLOAT);
    let mut type_proto = Vec::new();
    put_bytes(&mut type_proto, TYPE_TENSOR, &tensor_type);
    let mut value_info = Vec::new();
    put_bytes(&mut value_info, VALUE_INFO_NAME, output.as_bytes());
    put_bytes(&mut value_info, VALUE_INFO_TYPE, &type_proto);
    put_bytes(&mut out, GRAPH_OUTPUT, &value_info);
    Ok(out)
}

fn conv_transpose_as_conv(
    node: Node,
    weights: &HashMap<String, Initializer>,
    added: &mut Vec<Initializer>,
) -> Result<Vec<Node>> {
    let what = || format!("ConvTranspose {}", node.name);
    let weight = node
        .inputs
        .get(1)
        .and_then(|name| weights.get(name))
        .ok_or_else(|| anyhow!("{}: weight is not an initializer", what()))?;
    let &[cin, cout, kh, kw] = &weight.dims[..] else {
        bail!("{}: weight has shape {:?}", what(), weight.dims);
    };
    let (cin, cout, kh, kw) = (cin as usize, cout as usize, kh as usize, kw as usize);
    let strides = node.attribute("strides")?.ints.unwrap_or(vec![1, 1]);
    let pads = node.attribute("pads")?.ints.unwrap_or(vec![0; 4]);
    let kernel = node.attribute("kernel_shape")?.ints;
    let plain = node.attribute("group")?.int.unwrap_or(1) == 1
        && node
            .attribute("dilations")?
            .ints
            .is_none_or(|d| d == [1, 1])
        && node
            .attribute("output_padding")?
            .ints
            .is_none_or(|p| p == [0, 0])
        && node.attribute("output_shape")?.ints.is_none()
        && node
            .attribute("auto_pad")?
            .string
            .is_none_or(|s| s == b"NOTSET")
        && kernel.is_none_or(|k| k == [kh as i64, kw as i64])
        && pads.len() == 4;
    ensure!(plain, "{}: attributes this rewrite doesn't handle", what());
    let values = weight.floats()?;
    let bias = node.inputs.get(2).filter(|name| !name.is_empty());

    if strides == [1, 1] {
        let mut flipped = vec![0.0f32; values.len()];
        for ci in 0..cin {
            for co in 0..cout {
                for y in 0..kh {
                    for x in 0..kw {
                        flipped[((co * cin + ci) * kh + y) * kw + x] =
                            values[((ci * cout + co) * kh + (kh - 1 - y)) * kw + (kw - 1 - x)];
                    }
                }
            }
        }
        let kernel = [kh as i64, kw as i64];
        let conv_pads: Vec<i64> = pads
            .iter()
            .zip(kernel.iter().cycle())
            .map(|(&p, &k)| k - 1 - p)
            .collect();
        ensure!(
            conv_pads.iter().all(|&p| p >= 0),
            "{}: pads {pads:?} are larger than the kernel",
            what()
        );
        let weight_name = format!("{}_as_conv", weight.name);
        added.push(Initializer::from_floats(
            &weight_name,
            &[cout, cin, kh, kw],
            &flipped,
        ));
        let mut inputs = vec![node.inputs[0].clone(), weight_name];
        inputs.extend(bias.cloned());
        return Ok(vec![Node::new(
            "Conv",
            &node.name,
            inputs,
            node.outputs,
            vec![
                ints_attribute("kernel_shape", &kernel),
                ints_attribute("pads", &conv_pads),
                ints_attribute("strides", &[1, 1]),
            ],
        )]);
    }

    ensure!(
        strides == [2, 2] && (kh, kw) == (2, 2) && pads == [0; 4],
        "{}: strides {strides:?}, kernel {kh}x{kw}, pads {pads:?} have no Conv rewrite",
        what()
    );
    let mut regrouped = vec![0.0f32; values.len()];
    for ci in 0..cin {
        for co in 0..cout {
            for k in 0..4 {
                regrouped[(co * 4 + k) * cin + ci] = values[(ci * cout + co) * 4 + k];
            }
        }
    }
    let weight_name = format!("{}_as_conv", weight.name);
    added.push(Initializer::from_floats(
        &weight_name,
        &[cout * 4, cin, 1, 1],
        &regrouped,
    ));
    let mut inputs = vec![node.inputs[0].clone(), weight_name];
    if let Some(bias) = bias {
        let bias = weights
            .get(bias)
            .ok_or_else(|| anyhow!("{}: bias is not an initializer", what()))?;
        let repeated: Vec<f32> = bias.floats()?.iter().flat_map(|&b| [b; 4]).collect();
        let bias_name = format!("{}_as_conv", bias.name);
        added.push(Initializer::from_floats(&bias_name, &[cout * 4], &repeated));
        inputs.push(bias_name);
    }
    let spread = format!("{}_before_depth_to_space", node.outputs[0]);
    Ok(vec![
        Node::new(
            "Conv",
            &node.name,
            inputs,
            vec![spread.clone()],
            vec![
                ints_attribute("kernel_shape", &[1, 1]),
                ints_attribute("strides", &[1, 1]),
            ],
        ),
        Node::new(
            "DepthToSpace",
            &format!("{}_depth_to_space", node.name),
            vec![spread],
            node.outputs,
            vec![
                int_attribute("blocksize", 2),
                string_attribute("mode", b"CRD"),
            ],
        ),
    ])
}

fn crop_as_slice(
    node: Node,
    weights: &HashMap<String, Initializer>,
    added: &mut Vec<Initializer>,
) -> Result<Node> {
    let what = || format!("Pad {}", node.name);
    ensure!(
        node.attribute("mode")?
            .string
            .is_none_or(|m| m == b"constant"),
        "{}: not a constant pad",
        what()
    );
    let pads = node
        .inputs
        .get(1)
        .and_then(|name| weights.get(name))
        .ok_or_else(|| anyhow!("{}: pads are not an initializer", what()))?
        .int64s()?;
    let rank = pads.len() / 2;
    ensure!(
        pads.len() % 2 == 0 && pads.iter().all(|&p| p <= 0),
        "{}: pads {pads:?} are not a crop",
        what()
    );
    let (mut starts, mut ends, mut axes) = (Vec::new(), Vec::new(), Vec::new());
    for axis in 0..rank {
        let (begin, end) = (pads[axis], pads[axis + rank]);
        if begin != 0 || end != 0 {
            starts.push(-begin);
            ends.push(if end == 0 { i64::MAX } else { end });
            axes.push(axis as i64);
        }
    }
    let mut inputs = vec![node.inputs[0].clone()];
    for (part, values) in [("starts", starts), ("ends", ends), ("axes", axes)] {
        let name = format!("{}_{part}", node.name);
        added.push(Initializer::from_int64s(&name, &values));
        inputs.push(name);
    }
    Ok(Node::new("Slice", &node.name, inputs, node.outputs, vec![]))
}

fn cast(from: &str, to: &str, data_type: i64) -> Node {
    Node::new(
        "Cast",
        &format!("cast_{to}"),
        vec![from.to_string()],
        vec![to.to_string()],
        vec![int_attribute("to", data_type)],
    )
}

struct Node {
    inputs: Vec<String>,
    outputs: Vec<String>,
    name: String,
    op_type: String,
    domain: String,
    attributes: Vec<Vec<u8>>,
    /// Fields this rewrite doesn't read (doc string, metadata), copied through.
    other: Vec<u8>,
}

#[derive(Default)]
struct Attribute {
    int: Option<i64>,
    string: Option<Vec<u8>>,
    ints: Option<Vec<i64>>,
}

impl Node {
    fn new(
        op_type: &str,
        name: &str,
        inputs: Vec<String>,
        outputs: Vec<String>,
        attributes: Vec<Vec<u8>>,
    ) -> Self {
        Self {
            inputs,
            outputs,
            name: name.to_string(),
            op_type: op_type.to_string(),
            domain: String::new(),
            attributes,
            other: Vec::new(),
        }
    }

    fn parse(buf: &[u8]) -> Result<Self> {
        let mut node = Self::new("", "", Vec::new(), Vec::new(), Vec::new());
        for field in fields(buf) {
            let field = field?;
            match field.number {
                NODE_INPUT => node.inputs.push(field.string()?),
                NODE_OUTPUT => node.outputs.push(field.string()?),
                NODE_NAME => node.name = field.string()?,
                NODE_OP_TYPE => node.op_type = field.string()?,
                NODE_ATTRIBUTE => node.attributes.push(field.bytes()?.to_vec()),
                NODE_DOMAIN => node.domain = field.string()?,
                _ => node.other.extend_from_slice(field.raw),
            }
        }
        ensure!(
            node.domain.is_empty() || node.domain == "ai.onnx",
            "node {} is in domain {}",
            node.name,
            node.domain
        );
        Ok(node)
    }

    fn attribute(&self, name: &str) -> Result<Attribute> {
        for raw in &self.attributes {
            let mut attribute = Attribute::default();
            let mut found = false;
            for field in fields(raw) {
                let field = field?;
                match field.number {
                    ATTR_NAME => found = field.bytes()? == name.as_bytes(),
                    ATTR_INT => attribute.int = Some(field.varint()? as i64),
                    ATTR_STRING => attribute.string = Some(field.bytes()?.to_vec()),
                    ATTR_INTS => field.int64s(attribute.ints.get_or_insert_default())?,
                    _ => {}
                }
            }
            if found {
                return Ok(attribute);
            }
        }
        Ok(Attribute::default())
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for input in &self.inputs {
            put_bytes(&mut out, NODE_INPUT, input.as_bytes());
        }
        for output in &self.outputs {
            put_bytes(&mut out, NODE_OUTPUT, output.as_bytes());
        }
        put_bytes(&mut out, NODE_NAME, self.name.as_bytes());
        put_bytes(&mut out, NODE_OP_TYPE, self.op_type.as_bytes());
        for attribute in &self.attributes {
            put_bytes(&mut out, NODE_ATTRIBUTE, attribute);
        }
        if !self.domain.is_empty() {
            put_bytes(&mut out, NODE_DOMAIN, self.domain.as_bytes());
        }
        out.extend_from_slice(&self.other);
        out
    }
}

fn attribute(name: &str, kind: i64, value: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes(&mut out, ATTR_NAME, name.as_bytes());
    value(&mut out);
    put_int(&mut out, ATTR_TYPE, kind);
    out
}

fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    attribute(name, ATTR_TYPE_INT, |out| put_int(out, ATTR_INT, value))
}

fn string_attribute(name: &str, value: &[u8]) -> Vec<u8> {
    attribute(name, ATTR_TYPE_STRING, |out| {
        put_bytes(out, ATTR_STRING, value)
    })
}

fn ints_attribute(name: &str, values: &[i64]) -> Vec<u8> {
    attribute(name, ATTR_TYPE_INTS, |out| {
        for &v in values {
            put_int(out, ATTR_INTS, v);
        }
    })
}

struct Initializer {
    name: String,
    dims: Vec<i64>,
    data_type: i64,
    raw_data: Vec<u8>,
}

impl Initializer {
    fn parse(buf: &[u8]) -> Result<Self> {
        let mut tensor = Self {
            name: String::new(),
            dims: Vec::new(),
            data_type: 0,
            raw_data: Vec::new(),
        };
        let mut has_raw_data = false;
        let mut other = Vec::new();
        for field in fields(buf) {
            let field = field?;
            match field.number {
                TENSOR_DIMS => field.int64s(&mut tensor.dims)?,
                TENSOR_DATA_TYPE => tensor.data_type = field.varint()? as i64,
                TENSOR_NAME => tensor.name = field.string()?,
                TENSOR_RAW_DATA => {
                    tensor.raw_data = field.bytes()?.to_vec();
                    has_raw_data = true;
                }
                TENSOR_DOC_STRING => {}
                // Written out as DEFAULT (0): the values are in this file.
                TENSOR_DATA_LOCATION if field.varint()? == 0 => {}
                n => other.push(n),
            }
        }
        ensure!(
            has_raw_data && other.is_empty(),
            "initializer {} stores its values in fields {other:?}, not raw_data",
            tensor.name
        );
        Ok(tensor)
    }

    fn floats(&self) -> Result<Vec<f32>> {
        self.values(FLOAT, f32::from_le_bytes)
    }

    fn int64s(&self) -> Result<Vec<i64>> {
        self.values(INT64, i64::from_le_bytes)
    }

    fn values<T, const N: usize>(&self, data_type: i64, read: fn([u8; N]) -> T) -> Result<Vec<T>> {
        let count: i64 = self.dims.iter().product();
        ensure!(
            self.data_type == data_type && self.raw_data.len() == count as usize * N,
            "initializer {} has type {} and {} bytes for shape {:?}, expected type {data_type}",
            self.name,
            self.data_type,
            self.raw_data.len(),
            self.dims
        );
        Ok(self
            .raw_data
            .chunks_exact(N)
            .map(|b| read(b.try_into().expect("chunk has N bytes")))
            .collect())
    }

    fn from_floats(name: &str, dims: &[usize], values: &[f32]) -> Self {
        Self {
            name: name.to_string(),
            dims: dims.iter().map(|&d| d as i64).collect(),
            data_type: FLOAT,
            raw_data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn from_int64s(name: &str, values: &[i64]) -> Self {
        Self {
            name: name.to_string(),
            dims: vec![values.len() as i64],
            data_type: INT64,
            raw_data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.raw_data.len() + 64);
        for &dim in &self.dims {
            put_int(&mut out, TENSOR_DIMS, dim);
        }
        put_int(&mut out, TENSOR_DATA_TYPE, self.data_type);
        put_bytes(&mut out, TENSOR_NAME, self.name.as_bytes());
        put_bytes(&mut out, TENSOR_RAW_DATA, &self.raw_data);
        out
    }
}

fn value_info_name(buf: &[u8]) -> Result<String> {
    for field in fields(buf) {
        let field = field?;
        if field.number == VALUE_INFO_NAME {
            return field.string();
        }
    }
    bail!("graph input or output has no name")
}

enum Wire<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

struct Field<'a> {
    number: u32,
    value: Wire<'a>,
    /// The whole field, tag included, for copying it through unchanged.
    raw: &'a [u8],
}

impl<'a> Field<'a> {
    fn bytes(&self) -> Result<&'a [u8]> {
        match self.value {
            Wire::Bytes(b) => Ok(b),
            _ => bail!("field {} is not length-delimited", self.number),
        }
    }

    fn string(&self) -> Result<String> {
        String::from_utf8(self.bytes()?.to_vec())
            .with_context(|| format!("field {} is not UTF-8", self.number))
    }

    fn varint(&self) -> Result<u64> {
        match self.value {
            Wire::Varint(v) => Ok(v),
            _ => bail!("field {} is not a varint", self.number),
        }
    }

    /// A repeated int64, written one per field or packed.
    fn int64s(&self, out: &mut Vec<i64>) -> Result<()> {
        match self.value {
            Wire::Varint(v) => out.push(v as i64),
            Wire::Bytes(packed) => {
                let mut pos = 0;
                while pos < packed.len() {
                    out.push(read_varint(packed, &mut pos)? as i64);
                }
            }
            Wire::Fixed => bail!("field {} is not an int64", self.number),
        }
        Ok(())
    }
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *buf
            .get(*pos)
            .ok_or_else(|| anyhow!("varint runs past the end at byte {pos}"))?;
        *pos += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("varint longer than 10 bytes at byte {pos}")
}

fn fields(buf: &[u8]) -> impl Iterator<Item = Result<Field<'_>>> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        if pos >= buf.len() {
            return None;
        }
        let start = pos;
        let field = (|| {
            let key = read_varint(buf, &mut pos)?;
            let number = (key >> 3) as u32;
            let value = match key & 7 {
                0 => Wire::Varint(read_varint(buf, &mut pos)?),
                1 => {
                    pos += 8;
                    Wire::Fixed
                }
                2 => {
                    let len = read_varint(buf, &mut pos)? as usize;
                    let data = buf
                        .get(pos..pos.saturating_add(len))
                        .ok_or_else(|| anyhow!("field {number} runs past the end"))?;
                    pos += len;
                    Wire::Bytes(data)
                }
                5 => {
                    pos += 4;
                    Wire::Fixed
                }
                wire => bail!("field {number} has unsupported wire type {wire}"),
            };
            ensure!(pos <= buf.len(), "field {number} runs past the end");
            Ok(Field {
                number,
                value,
                raw: &buf[start..pos],
            })
        })();
        if field.is_err() {
            pos = buf.len();
        }
        Some(field)
    })
}

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn put_int(out: &mut Vec<u8>, number: u32, value: i64) {
    put_varint(out, u64::from(number) << 3);
    put_varint(out, value as u64);
}

fn put_bytes(out: &mut Vec<u8>, number: u32, data: &[u8]) {
    put_varint(out, u64::from(number) << 3 | 2);
    put_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

#[cfg(test)]
mod tests {
    use super::prepare_denoise_model;
    use ndarray::Array4;
    use ort::session::{OutputSelector, RunOptions};
    use ort::value::Tensor;

    /// Needs the downloaded model and ONNX Runtime, so it runs on request:
    /// `NIND_MODEL=<nind_denoise_utnet_684.onnx> ORT_DYLIB_PATH=resources/libonnxruntime.so
    /// cargo test --lib onnx_rewrite -- --ignored`
    #[test]
    #[ignore]
    fn rewritten_model_matches_the_original() {
        let path = std::env::var("NIND_MODEL").expect("NIND_MODEL names the model file");
        let original = std::fs::read(path).unwrap();
        let mut seed = 1u32;
        let input = Array4::from_shape_fn((1, 3, 504, 504), |_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        });
        let run = |model: &[u8]| {
            let mut session = crate::ai::models::session_builder()
                .unwrap()
                .commit_from_memory(model)
                .unwrap();
            let options = RunOptions::new()
                .unwrap()
                .with_outputs(OutputSelector::no_default().with("output"));
            let outputs = session
                .run_with_options(
                    ort::inputs![Tensor::from_array(input.clone()).unwrap()],
                    &options,
                )
                .unwrap();
            outputs[0].try_extract_array::<f32>().unwrap().to_owned()
        };

        let reference = run(&original);
        for (half, tolerance) in [(false, 1e-5), (true, 2e-3)] {
            let output = run(&prepare_denoise_model(&original, half).unwrap());
            assert_eq!(output.shape(), reference.shape(), "half {half}");
            let worst = output
                .iter()
                .zip(reference.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < tolerance, "half {half}: max difference {worst}");
            eprintln!("half {half}: max difference {worst}");
        }
    }
}
