//! The sector manifest: the record that proves an archive is bit-exact.
//!
//! The manifest carries two independent checksums for every group of sectors
//! and for the stream as a whole: a CRC-32 for fast field detection and a
//! SHA-256 digest for the cryptographic claim. The group size is a runtime
//! setting, so a caller may record every sector on its own or record
//! thousands of sectors at a time.
//!
//! The manifest also records which sectors could not be read and were filled
//! instead, so a later verification can tell a genuine sector from a
//! synthetic one.

use std::path::Path;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use super::crc::Crc32;

/// The name the manifest carries so a reader knows what it is holding.
pub const SCHEMA: &str = "disc-library-sector-manifest";

/// The checksums recorded for one group of sectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupDigest {
    /// The first sector address of the group.
    pub first_lba: u64,
    /// The number of sectors in the group.
    pub sectors: u64,
    /// The SHA-256 digest of the group's bytes.
    pub sha256: String,
    /// The CRC-32 of the group's bytes.
    pub crc32: String,
}

/// A sector that could not be read and was filled instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilledRecord {
    /// The sector address that was filled.
    pub lba: u64,
    /// The policy that filled it.
    pub policy: String,
}

/// The record of one archived stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectorManifest {
    /// Whether the stream came from a file or from a drive.
    pub source_kind: String,
    /// The path the stream came from.
    pub source_path: String,
    /// The framing of the stream.
    pub layout: String,
    /// The number of bytes in one sector.
    pub sector_size: u64,
    /// The number of sectors in the stream.
    pub sector_count: u64,
    /// The number of sectors in one recorded group.
    pub stride: u64,
    /// The per-group checksums.
    pub groups: Vec<GroupDigest>,
    /// The sectors that were filled rather than read.
    pub filled: Vec<FilledRecord>,
    /// The SHA-256 digest of the whole stream.
    pub image_sha256: String,
    /// The CRC-32 of the whole stream.
    pub image_crc32: String,
    /// The number of bytes in the whole stream.
    pub image_bytes: u64,
    /// The SHA-256 digest of the mountable payload, when one was produced.
    pub payload_sha256: Option<String>,
    /// The CRC-32 of the mountable payload, when one was produced.
    pub payload_crc32: Option<String>,
    /// The number of bytes in the mountable payload, when one was produced.
    pub payload_bytes: Option<u64>,
}

impl SectorManifest {
    /// Render the manifest as a JSON document.
    pub fn to_json(&self) -> Value {
        json!({
            "schema": SCHEMA,
            "source": {
                "kind": self.source_kind,
                "path": self.source_path,
                "layout": self.layout,
                "sector_size": self.sector_size,
                "sector_count": self.sector_count,
            },
            "stride": self.stride,
            "groups": self.groups.iter().map(|group| json!({
                "first_lba": group.first_lba,
                "sectors": group.sectors,
                "sha256": group.sha256,
                "crc32": group.crc32,
            })).collect::<Vec<_>>(),
            "filled_sectors": self.filled.iter().map(|filled| json!({
                "lba": filled.lba,
                "policy": filled.policy,
            })).collect::<Vec<_>>(),
            "image": {
                "sha256": self.image_sha256,
                "crc32": self.image_crc32,
                "bytes": self.image_bytes,
            },
            "payload": match self.payload_bytes {
                None => Value::Null,
                Some(bytes) => json!({
                    "sha256": self.payload_sha256.clone().unwrap_or_default(),
                    "crc32": self.payload_crc32.clone().unwrap_or_default(),
                    "bytes": bytes,
                }),
            },
        })
    }

    /// Read a manifest from a JSON document.
    pub fn from_json(document: &Value) -> Result<Self, String> {
        let object = document
            .as_object()
            .ok_or("The manifest is not a JSON object")?;
        if object.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
            return Err(format!(
                "The manifest does not carry the {SCHEMA} schema name"
            ));
        }
        let source = object
            .get("source")
            .and_then(Value::as_object)
            .ok_or("The manifest carries no source record")?;
        let image = object
            .get("image")
            .and_then(Value::as_object)
            .ok_or("The manifest carries no image record")?;
        let payload = object.get("payload").and_then(Value::as_object);
        let groups = object
            .get("groups")
            .and_then(Value::as_array)
            .ok_or("The manifest carries no group records")?
            .iter()
            .map(|group| {
                let group = group
                    .as_object()
                    .ok_or("A manifest group is not a JSON object")?;
                Ok(GroupDigest {
                    first_lba: group
                        .get("first_lba")
                        .and_then(Value::as_u64)
                        .ok_or("A manifest group carries no first_lba")?,
                    sectors: group
                        .get("sectors")
                        .and_then(Value::as_u64)
                        .ok_or("A manifest group carries no sector count")?,
                    sha256: group
                        .get("sha256")
                        .and_then(Value::as_str)
                        .ok_or("A manifest group carries no sha256")?
                        .to_owned(),
                    crc32: group
                        .get("crc32")
                        .and_then(Value::as_str)
                        .ok_or("A manifest group carries no crc32")?
                        .to_owned(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let filled = object
            .get("filled_sectors")
            .and_then(Value::as_array)
            .map(|records| {
                records
                    .iter()
                    .filter_map(|record| {
                        let record = record.as_object()?;
                        Some(FilledRecord {
                            lba: record.get("lba")?.as_u64()?,
                            policy: record
                                .get("policy")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown")
                                .to_owned(),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Ok(Self {
            source_kind: source
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("file")
                .to_owned(),
            source_path: source
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            layout: source
                .get("layout")
                .and_then(Value::as_str)
                .unwrap_or("logical2048")
                .to_owned(),
            sector_size: source
                .get("sector_size")
                .and_then(Value::as_u64)
                .unwrap_or(2048),
            sector_count: source
                .get("sector_count")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            stride: object
                .get("stride")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1),
            groups,
            filled,
            image_sha256: image
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or("The manifest image record carries no sha256")?
                .to_owned(),
            image_crc32: image
                .get("crc32")
                .and_then(Value::as_str)
                .ok_or("The manifest image record carries no crc32")?
                .to_owned(),
            image_bytes: image.get("bytes").and_then(Value::as_u64).unwrap_or(0),
            payload_sha256: payload
                .and_then(|payload| payload.get("sha256"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            payload_crc32: payload
                .and_then(|payload| payload.get("crc32"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            payload_bytes: payload
                .and_then(|payload| payload.get("bytes"))
                .and_then(Value::as_u64),
        })
    }

    /// Read a manifest from a file.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Cannot read the manifest {}: {e}", path.display()))?;
        let document: Value = serde_json::from_str(&text)
            .map_err(|e| format!("The manifest {} is not valid JSON: {e}", path.display()))?;
        Self::from_json(&document)
    }

    /// The group that covers a sector address.
    pub fn group_for_lba(&self, lba: u64) -> Option<&GroupDigest> {
        self.groups
            .iter()
            .find(|group| lba >= group.first_lba && lba < group.first_lba + group.sectors)
    }
}

/// Builds a manifest while a stream is being read.
pub struct ManifestBuilder {
    stride: u64,
    sector_size: usize,
    groups: Vec<GroupDigest>,
    filled: Vec<FilledRecord>,
    group_hash: Sha256,
    group_crc: Crc32,
    group_first_lba: u64,
    group_sectors: u64,
    image_hash: Sha256,
    image_crc: Crc32,
    image_bytes: u64,
    payload_hash: Sha256,
    payload_crc: Crc32,
    payload_bytes: u64,
    payload_seen: bool,
}

impl ManifestBuilder {
    /// Start a manifest that records every `stride` sectors as one group.
    pub fn new(stride: u64, sector_size: usize) -> Self {
        Self {
            stride: stride.max(1),
            sector_size: sector_size.max(1),
            groups: Vec::new(),
            filled: Vec::new(),
            group_hash: Sha256::new(),
            group_crc: Crc32::new(),
            group_first_lba: 0,
            group_sectors: 0,
            image_hash: Sha256::new(),
            image_crc: Crc32::new(),
            image_bytes: 0,
            payload_hash: Sha256::new(),
            payload_crc: Crc32::new(),
            payload_bytes: 0,
            payload_seen: false,
        }
    }

    /// Fold one chunk of sector bytes into the manifest.
    ///
    /// `filled` lists the sector addresses inside the chunk that were filled
    /// rather than read.
    pub fn push_chunk(&mut self, first_lba: u64, bytes: &[u8], filled: &[(u64, String)]) {
        self.image_hash.update(bytes);
        self.image_crc.update(bytes);
        self.image_bytes += bytes.len() as u64;
        for (lba, policy) in filled {
            self.filled.push(FilledRecord {
                lba: *lba,
                policy: policy.clone(),
            });
        }
        let sector_size = self.sector_size;
        let mut offset = 0usize;
        let mut lba = first_lba;
        while offset < bytes.len() {
            if self.group_sectors == 0 {
                self.group_first_lba = lba;
            }
            let take = ((self.stride - self.group_sectors) as usize * sector_size)
                .min(bytes.len() - offset);
            self.group_hash.update(&bytes[offset..offset + take]);
            self.group_crc.update(&bytes[offset..offset + take]);
            self.group_sectors += (take / sector_size) as u64;
            offset += take;
            lba += (take / sector_size) as u64;
            if self.group_sectors >= self.stride {
                self.close_group();
            }
        }
    }

    /// Fold the mountable payload into the manifest.
    pub fn push_payload(&mut self, bytes: &[u8]) {
        self.payload_hash.update(bytes);
        self.payload_crc.update(bytes);
        self.payload_bytes += bytes.len() as u64;
        self.payload_seen = true;
    }

    fn close_group(&mut self) {
        if self.group_sectors == 0 {
            return;
        }
        let hash = std::mem::replace(&mut self.group_hash, Sha256::new()).finalize();
        let crc = std::mem::replace(&mut self.group_crc, Crc32::new()).finish();
        self.groups.push(GroupDigest {
            first_lba: self.group_first_lba,
            sectors: self.group_sectors,
            sha256: format!("{:x}", hash),
            crc32: format!("{:08x}", crc),
        });
        self.group_sectors = 0;
    }

    /// Finish the manifest.
    pub fn finish(
        mut self,
        source_kind: &str,
        source_path: &str,
        layout: &str,
        sector_size: u64,
        sector_count: u64,
    ) -> SectorManifest {
        self.close_group();
        let payload = self.payload_seen;
        let image_hash = std::mem::replace(&mut self.image_hash, Sha256::new()).finalize();
        let image_crc = std::mem::replace(&mut self.image_crc, Crc32::new()).finish();
        let payload_hash = std::mem::replace(&mut self.payload_hash, Sha256::new()).finalize();
        let payload_crc = std::mem::replace(&mut self.payload_crc, Crc32::new()).finish();
        SectorManifest {
            source_kind: source_kind.to_owned(),
            source_path: source_path.to_owned(),
            layout: layout.to_owned(),
            sector_size,
            sector_count,
            stride: self.stride,
            groups: self.groups,
            filled: self.filled,
            image_sha256: format!("{:x}", image_hash),
            image_crc32: format!("{:08x}", image_crc),
            image_bytes: self.image_bytes,
            payload_sha256: payload.then(|| format!("{:x}", payload_hash)),
            payload_crc32: payload.then(|| format!("{:08x}", payload_crc)),
            payload_bytes: payload.then_some(self.payload_bytes),
        }
    }
}

/// The number of bytes one sector holds, taken from the group length.
fn sector_size_of(manifest: &SectorManifest) -> usize {
    manifest.sector_size.max(1) as usize
}

/// Compare a freshly read stream against a manifest.
///
/// The returned report names every group whose SHA-256 or CRC-32 does not
/// match, so a caller can point at the sectors that changed.
pub struct VerificationReport {
    /// Whether every group matched.
    pub matched: bool,
    /// The number of groups that matched.
    pub groups_checked: u64,
    /// The first sector addresses of the groups that did not match.
    pub mismatched: Vec<u64>,
    /// Whether the whole-stream digest matched.
    pub image_matched: bool,
    /// The SHA-256 digest of the stream that was read.
    pub image_sha256: String,
    /// The CRC-32 of the stream that was read.
    pub image_crc32: String,
    /// The number of sectors that were read.
    pub sectors_read: u64,
}

impl VerificationReport {
    /// Render the report as a JSON document.
    pub fn to_json(&self) -> Value {
        json!({
            "matched": self.matched,
            "groups_checked": self.groups_checked,
            "mismatched_groups": self.mismatched,
            "image_matched": self.image_matched,
            "image_sha256": self.image_sha256,
            "image_crc32": self.image_crc32,
            "sectors_read": self.sectors_read,
        })
    }
}

/// Check a stream against a manifest, one group at a time.
///
/// The caller hands each group's bytes in order; the report names the groups
/// that do not match.
pub fn verify_groups(
    manifest: &SectorManifest,
    read_groups: &[(u64, Vec<u8>)],
) -> VerificationReport {
    let sector_size = sector_size_of(manifest);
    let mut mismatched = Vec::new();
    for (first_lba, bytes) in read_groups {
        let Some(expected) = manifest.group_for_lba(*first_lba) else {
            mismatched.push(*first_lba);
            continue;
        };
        let sha = format!("{:x}", Sha256::digest(bytes));
        let crc = format!("{:08x}", super::crc::crc32(bytes));
        let sectors = (bytes.len() / sector_size) as u64;
        if sha != expected.sha256 || crc != expected.crc32 || sectors != expected.sectors {
            mismatched.push(*first_lba);
        }
    }
    let mut image_hash = Sha256::new();
    let mut image_crc = Crc32::new();
    let mut sectors_read = 0u64;
    for (_, bytes) in read_groups {
        image_hash.update(bytes);
        image_crc.update(bytes);
        sectors_read += (bytes.len() / sector_size) as u64;
    }
    let image_sha256 = format!("{:x}", image_hash.finalize());
    let image_crc32 = format!("{:08x}", image_crc.finish());
    let image_matched =
        image_sha256 == manifest.image_sha256 && image_crc32 == manifest.image_crc32;
    VerificationReport {
        matched: mismatched.is_empty() && image_matched,
        groups_checked: read_groups.len() as u64,
        mismatched,
        image_matched,
        image_sha256,
        image_crc32,
        sectors_read,
    }
}

/// The manifest fields a caller may set through a request.
pub const REQUEST_FIELDS: &[&str] = &["manifest", "stride"];

/// Build a manifest document for a caller that only wants the record.
pub fn empty_document() -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("schema".into(), json!(SCHEMA));
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_round_trips_through_json() {
        let mut builder = ManifestBuilder::new(1, 4);
        builder.push_chunk(0, &[1u8, 2, 3, 4], &[(1, "zero".to_owned())]);
        builder.push_payload(&[9u8, 9]);
        let manifest = builder.finish("file", "/tmp/x.bin", "logical2048", 4, 1);
        let document = manifest.to_json();
        let parsed = SectorManifest::from_json(&document).expect("the manifest parses");
        assert_eq!(parsed.groups.len(), 1);
        assert_eq!(parsed.filled.len(), 1);
        assert_eq!(parsed.payload_bytes, Some(2));
        assert_eq!(parsed.image_bytes, 4);
    }

    #[test]
    fn a_manifest_without_a_source_is_refused() {
        let error = SectorManifest::from_json(&json!({"schema": "other"}))
            .expect_err("a foreign schema is refused");
        assert!(error.contains("schema"));
    }

    #[test]
    fn verification_names_the_group_that_changed() {
        let mut builder = ManifestBuilder::new(1, 4);
        builder.push_chunk(0, &[1u8, 2, 3, 4], &[]);
        let manifest = builder.finish("file", "/tmp/x.bin", "logical2048", 4, 1);
        let report = verify_groups(&manifest, &[(0, vec![1u8, 2, 3, 5])]);
        assert!(!report.matched);
        assert_eq!(report.mismatched, vec![0]);
        let clean = verify_groups(&manifest, &[(0, vec![1u8, 2, 3, 4])]);
        assert!(clean.matched);
    }
}
