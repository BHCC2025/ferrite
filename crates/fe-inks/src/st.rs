//! A checkpoint spread over many safetensors files: every file's header is read once, each tensor is found by name,
//! and a rank reads only its byte spans (see `split`). Also opens a folder of header-only fixtures (each file's
//! header JSON saved as `<file>.json`) so the map and the split can be checked without the weights.
use anyhow::{bail, Context, Result};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    BF16,
    F16,
    F32,
    I16,
    I32,
    U8,
}

impl Dtype {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "BF16" => Dtype::BF16,
            "F16" => Dtype::F16,
            "F32" => Dtype::F32,
            "I16" => Dtype::I16,
            "I32" => Dtype::I32,
            "U8" => Dtype::U8,
            d => bail!("dtype {d} unsupported"),
        })
    }
    pub fn size(self) -> usize {
        match self {
            Dtype::U8 => 1,
            Dtype::BF16 | Dtype::F16 | Dtype::I16 => 2,
            Dtype::F32 | Dtype::I32 => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    /// index into `MultiSt::files`
    pub file: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// absolute byte offset of the data in its file
    pub start: u64,
    pub bytes: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug)]
pub struct StFile {
    pub name: String,
    /// None for a header-only fixture
    pub path: Option<PathBuf>,
    /// 8 + header length: where the data starts
    pub data_start: u64,
    /// file size implied by the header (data_start + the last data offset)
    pub size: u64,
}

/// `count` runs of `len` bytes, the i-th at `off + i * stride` (count 1: one contiguous range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub off: u64,
    pub len: u64,
    pub stride: u64,
    pub count: u64,
}

impl Span {
    pub fn range(off: u64, len: u64) -> Self {
        Span { off, len, stride: len, count: 1 }
    }
    pub fn bytes(&self) -> u64 {
        self.len * self.count
    }
    pub fn runs(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        (0..self.count).map(move |i| (self.off + i * self.stride, self.len))
    }
}

/// Largest single read when gathering a dense strided span.
pub const COALESCE: u64 = 16 << 20;

pub struct MultiSt {
    pub files: Vec<StFile>,
    pub tensors: HashMap<String, TensorInfo>,
    handles: Vec<Option<File>>,
}

fn parse_header(file: usize, data_start: u64, h: &Map<String, Value>, out: &mut HashMap<String, TensorInfo>) -> Result<u64> {
    let mut end = 0u64;
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for (k, v) in h {
        if k == "__metadata__" {
            continue;
        }
        let dtype = Dtype::parse(v["dtype"].as_str().with_context(|| format!("{k}: dtype"))?).with_context(|| k.clone())?;
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .with_context(|| format!("{k}: shape"))?
            .iter()
            .map(|x| x.as_u64().map(|y| y as usize).with_context(|| format!("{k}: shape")))
            .collect::<Result<_>>()?;
        let o = v["data_offsets"].as_array().with_context(|| format!("{k}: data_offsets"))?;
        let (a, b) = (o[0].as_u64().context("offset")?, o[1].as_u64().context("offset")?);
        let numel: usize = shape.iter().product();
        if b < a || (b - a) as usize != numel * dtype.size() {
            bail!("{k}: {} bytes for {shape:?} {dtype:?}", b.saturating_sub(a));
        }
        spans.push((a, b));
        end = end.max(b);
        let info = TensorInfo { file, dtype, shape, start: data_start + a, bytes: b - a };
        if out.insert(k.clone(), info).is_some() {
            bail!("tensor {k} is in more than one file");
        }
    }
    spans.sort();
    let mut at = 0;
    for (a, b) in spans {
        if a != at {
            bail!("data offsets leave a gap or overlap at {at}..{a}");
        }
        at = b;
    }
    Ok(end)
}

impl MultiSt {
    /// Every `*.safetensors` in `dir` (sorted by name).
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .with_context(|| format!("read {dir:?}"))?
            .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
            .filter(|n| n.ends_with(".safetensors"))
            .collect();
        names.sort();
        if names.is_empty() {
            bail!("{dir:?}: no .safetensors files");
        }
        let mut st = MultiSt { files: Vec::new(), tensors: HashMap::new(), handles: Vec::new() };
        for n in names {
            let path = dir.join(&n);
            let f = File::open(&path).with_context(|| format!("open {path:?}"))?;
            let mut n8 = [0u8; 8];
            f.read_exact_at(&mut n8, 0)?;
            let hl = u64::from_le_bytes(n8);
            if hl > 256 << 20 {
                bail!("{path:?}: header of {hl} bytes");
            }
            let mut hb = vec![0u8; hl as usize];
            f.read_exact_at(&mut hb, 8)?;
            let h: Map<String, Value> = serde_json::from_slice(&hb).with_context(|| format!("{path:?}: header"))?;
            let data_start = 8 + hl;
            let end = parse_header(st.files.len(), data_start, &h, &mut st.tensors).with_context(|| format!("{n}"))?;
            let size = f.metadata()?.len();
            if size != data_start + end {
                bail!("{path:?}: {size} bytes, the header describes {}", data_start + end);
            }
            st.files.push(StFile { name: n, path: Some(path), data_start, size });
            st.handles.push(Some(f));
        }
        Ok(st)
    }

    /// Header-only: `<dir>/<file>.safetensors.json` holds each file's header JSON as stored (its byte length is the
    /// header length, so offsets come out as in the real files).
    pub fn open_headers(dir: &Path) -> Result<Self> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .with_context(|| format!("read {dir:?}"))?
            .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
            .filter(|n| n.ends_with(".safetensors.json"))
            .collect();
        names.sort();
        if names.is_empty() {
            bail!("{dir:?}: no <file>.safetensors.json headers");
        }
        let mut st = MultiSt { files: Vec::new(), tensors: HashMap::new(), handles: Vec::new() };
        for n in names {
            let hb = std::fs::read(dir.join(&n))?;
            let h: Map<String, Value> = serde_json::from_slice(&hb).with_context(|| format!("{n}"))?;
            let data_start = 8 + hb.len() as u64;
            let end = parse_header(st.files.len(), data_start, &h, &mut st.tensors).with_context(|| format!("{n}"))?;
            let name = n.trim_end_matches(".json").to_string();
            st.files.push(StFile { name, path: None, data_start, size: data_start + end });
            st.handles.push(None);
        }
        Ok(st)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not found"))
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    pub fn file_of(&self, name: &str) -> Result<&str> {
        Ok(&self.files[self.info(name)?.file].name)
    }

    /// Check `model.safetensors.index.json`'s weight map against the headers: every listed tensor is in the file
    /// it names. Returns the number of tensors the index lists (files it leaves out, such as mtp.safetensors, are
    /// not an error).
    pub fn check_index(&self, index: &Value) -> Result<usize> {
        let wm = index["weight_map"].as_object().context("index: weight_map")?;
        for (k, f) in wm {
            let f = f.as_str().context("index: file name")?;
            let got = self.file_of(k).with_context(|| format!("index lists {k} in {f}"))?;
            if got != f {
                bail!("index lists {k} in {f}, the headers have it in {got}");
            }
        }
        Ok(wm.len())
    }

    /// Read the spans of `name` (offsets relative to the tensor's data) into one buffer, in span / run order.
    /// A strided span whose gaps are small (stride <= 4 x len: an expert's column half at TP2 is stride 2 x len,
    /// runs of 3.4-9.2 KB) is read as whole blocks of runs (up to `COALESCE` bytes a read) and gathered, instead of
    /// one read a run; a sparse one is read run by run.
    ///
    /// Load-time cost to revisit: gathering reads the gaps too, so a rank reads up to 2x the bytes of its gate / up
    /// column halves from disk (the alternative is ~10.6M small reads a rank on E255). What stays resident is only
    /// the rank's slices either way.
    pub fn read_spans(&self, name: &str, spans: &[Span]) -> Result<Vec<u8>> {
        let i = self.info(name)?;
        let f = self.handles[i.file].as_ref().with_context(|| format!("{name}: header-only checkpoint"))?;
        let total: u64 = spans.iter().map(Span::bytes).sum();
        let mut out = vec![0u8; total as usize];
        let mut at = 0usize;
        let mut block = Vec::new();
        for s in spans {
            if s.count > 0 && s.off + (s.count - 1) * s.stride + s.len > i.bytes {
                bail!("{name}: span {s:?} past the end ({} bytes)", i.bytes);
            }
            if s.count > 1 && s.stride > s.len && s.stride <= 4 * s.len {
                // runs per read: as many whole strides as fit COALESCE (at least one)
                let per = (COALESCE / s.stride).max(1);
                let mut r = 0;
                while r < s.count {
                    let n = per.min(s.count - r);
                    let span = (n - 1) * s.stride + s.len;
                    block.resize(span as usize, 0);
                    f.read_exact_at(&mut block, i.start + s.off + r * s.stride).with_context(|| format!("read {name}"))?;
                    for j in 0..n {
                        let o = (j * s.stride) as usize;
                        out[at..at + s.len as usize].copy_from_slice(&block[o..o + s.len as usize]);
                        at += s.len as usize;
                    }
                    r += n;
                }
            } else {
                for (off, len) in s.runs() {
                    f.read_exact_at(&mut out[at..at + len as usize], i.start + off).with_context(|| format!("read {name}"))?;
                    at += len as usize;
                }
            }
        }
        Ok(out)
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let b = self.info(name)?.bytes;
        self.read_spans(name, &[Span::range(0, b)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut h = Map::new();
        let mut off = 0u64;
        let mut data = Vec::new();
        for (n, dt, shape, bytes) in tensors {
            h.insert(n.to_string(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + bytes.len() as u64]}));
            off += bytes.len() as u64;
            data.extend_from_slice(bytes);
        }
        let hb = serde_json::to_vec(&Value::Object(h)).unwrap();
        let mut f = (hb.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(&hb);
        f.extend_from_slice(&data);
        std::fs::write(path, f).unwrap();
    }

    #[test]
    fn reads_strided_spans_across_files() {
        let dir = std::env::temp_dir().join(format!("fe-inks-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a: Vec<u8> = (0..64u8).collect();
        let b: Vec<u8> = (100..108u8).collect();
        write_st(&dir.join("a.safetensors"), &[("x", "I16", vec![4, 8], a.clone())]);
        write_st(&dir.join("b.safetensors"), &[("y", "BF16", vec![4], b.clone()), ("z", "U8", vec![2], vec![7, 9])]);
        let st = MultiSt::open_dir(&dir).unwrap();
        assert_eq!(st.files.len(), 2);
        assert_eq!(st.file_of("z").unwrap(), "b.safetensors");
        assert_eq!(st.read("y").unwrap(), b);
        // the second half of each 16-byte row of x (dense: read as one block and gathered)
        let got = st.read_spans("x", &[Span { off: 8, len: 8, stride: 16, count: 4 }]).unwrap();
        let want: Vec<u8> = (0..4).flat_map(|r| a[r * 16 + 8..r * 16 + 16].to_vec()).collect();
        assert_eq!(got, want);
        // sparse (stride > 4 x len): read run by run; two spans concatenate in order
        let got = st.read_spans("x", &[Span { off: 1, len: 3, stride: 20, count: 3 }, Span::range(60, 4)]).unwrap();
        let want: Vec<u8> = [1u8, 2, 3, 21, 22, 23, 41, 42, 43, 60, 61, 62, 63].to_vec();
        assert_eq!(got, want);
        assert!(st.read_spans("x", &[Span { off: 8, len: 8, stride: 16, count: 5 }]).is_err());
        assert!(st.read_spans("z", &[Span::range(1, 2)]).is_err());
        let idx = serde_json::json!({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}});
        assert_eq!(st.check_index(&idx).unwrap(), 2);
        let bad = serde_json::json!({"weight_map": {"x": "b.safetensors"}});
        assert!(st.check_index(&bad).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
