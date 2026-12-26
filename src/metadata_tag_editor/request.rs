/// Signal cancellation by setting the supplied flag. Each worker observes the
/// same token during parsing, streaming and immediately before publication.
pub fn operation_cancellable(input: &Value, cancel: Arc<AtomicBool>) -> R<Value> {
    run_operation(input, &BTreeSet::new(), cancel)
}

fn run_operation(
    input: &Value,
    default_tags: &BTreeSet<String>,
    cancel: Arc<AtomicBool>,
) -> R<Value> {
    let budget = IoBudget::from_shared();
    let space = Arc::new(Workspace {
        cancel,
        ceiling: budget.max_metadata_bytes,
        retained: AtomicU64::new(0),
        refused: AtomicBool::new(false),
    });
    in_workspace(Some(space), || execute_request(input, default_tags, budget))
}

fn extended_fields(container: Container, path: &Path, budget: &IoBudget) -> R<Value> {
    match container {
        Container::Flac => flac_fields(path, budget),
        Container::Mkv | Container::Webm => mkv_fields(path, budget),
        Container::Opus => opus_fields(path, budget),
        Container::Packed => packed_fields(path, budget),
        Container::Wav => wav_fields(path, budget),
        Container::Aiff => aiff_fields(path, budget),
        Container::Mp3 => mp3_fields(path, budget),
        Container::Mp4 | Container::M4a | Container::Mov => mp4_fields(path, budget),
    }
}

// Charge the tree before cloning or serializing it. Keys, values, and collection
// nodes all count, including many small objects inside an inventory.
fn field_bytes(value: &Value, depth: u8) -> R<u64> {
    if depth > 96 {
        return Err("Extended fields are nested too deeply".into());
    }
    let mut total = std::mem::size_of::<Value>() as u64;
    match value {
        Value::Object(fields) => {
            for (key, item) in fields {
                total = total
                    .saturating_add(64 + key.len() as u64)
                    .saturating_add(field_bytes(item, depth + 1)?);
            }
        }
        Value::Array(items) => {
            for item in items {
                total = total.saturating_add(field_bytes(item, depth + 1)?);
            }
        }
        Value::String(text) => total = total.saturating_add(text.len() as u64),
        _ => {}
    }
    Ok(total)
}

fn execute_request(
    input: &Value,
    default_tags: &BTreeSet<String>,
    mut budget: IoBudget,
) -> R<Value> {
    check_cancelled()?;
    reject_unknown_fields(input)?;
    let action = match input.get("action") {
        None => "inspect",
        Some(Value::String(text)) => text.as_str(),
        Some(_) => return Err("The action field must be text".into()),
    };
    if !matches!(
        action,
        "inspect" | "write" | "strip" | "export_sidecar" | "import_sidecar"
    ) {
        return Err(format!(
            "Unknown metadata_tag_editor action {action:?}; expected inspect, write, strip, export_sidecar or import_sidecar"
        ));
    }
    let options = parse_options(input)?;
    let flag = |key: &str| match input.get(key) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        _ => Err(format!("The {key} field must be true or false")),
    };
    let extended = flag("extended")?;
    let preview = flag("preview")?;
    if preview && !matches!(action, "write" | "strip" | "import_sidecar") {
        return Err("Preview requires write, strip or import_sidecar".into());
    }
    if extended && !matches!(action, "inspect" | "export_sidecar") {
        return Err("Extended output requires inspect or export_sidecar".into());
    }
    if let Some(fields) = input.get("fields") {
        if action != "write" || !fields.is_object() {
            return Err("Only write accepts a fields object".into());
        }
        retain(field_bytes(fields, 0)?.saturating_mul(3), "field inventory")?;
    }
    let count = input
        .get("sources")
        .and_then(Value::as_array)
        .map_or(1, Vec::len);
    retain(
        (count as u64).saturating_mul(1024),
        "source plans and results",
    )?;
    let sources = parse_sources(input, action)?;
    let batch = sources.len();
    let permits = WorkerPermits::acquire(batch_worker_count(budget.policy, batch))?;
    let workers = permits.0;
    if budget.max_metadata_bytes != UNBOUNDED_CEILING {
        let share = budget.max_metadata_bytes / workers as u64;
        budget.chunk_bytes = budget.chunk_bytes.min((share / 4).max(1) as usize);
    }
    let output = input.get("output");
    let mut results = if action == "inspect" {
        run_batch_indexed(&sources, workers, |_, source| {
            let (container, _) = detect_file(source, &budget)?;
            let module = acquire_container_module(container)?;
            debug_assert_eq!(module.get().family, container.family());
            debug_assert_eq!(module.get().crc_table.len(), 256);
            let tags = read_tags_path(container, source, &budget)?;
            let mut result = json!({
                "operation": "metadata_tag_editor", "action": action,
                "container": container.name(), "source": source.display().to_string(),
                "tags": tags_json(&tags), "tag_count": tags.len(),
            });
            if extended {
                result["fields"] = extended_fields(container, source, &budget)?;
            }
            check_cancelled()?;
            Ok(result)
        })?
    } else if action == "export_sidecar" {
        let source = &sources[0];
        let original = FileState::source(source)?;
        let (container, _) = detect_file(source, &budget)?;
        let _module = acquire_container_module(container)?;
        let sidecar = require_path(input, "sidecar")?;
        let tags = read_tags_path(container, source, &budget)?;
        let (target, format) = resolve_sidecar_target(&sidecar, &options)?;
        if extended && format != "json" {
            return Err("Extended export requires a JSON sidecar".into());
        }
        let fields = extended
            .then(|| extended_fields(container, source, &budget))
            .transpose()?;
        let staged = stage_sidecar(
            &target,
            &format,
            &tags,
            container,
            options.overwrite,
            fields.as_ref(),
        )?;
        let mut result = json!({
            "operation": "metadata_tag_editor", "action": action,
            "container": container.name(), "source": source.display().to_string(),
            "sidecar": target.display().to_string(), "format": format,
            "tags": tags_json(&tags), "tag_count": tags.len(),
        });
        if let Some(fields) = fields {
            result["fields"] = fields;
        }
        publish_edits(vec![Edit {
            source: source.clone(),
            original,
            imported: None,
            outputs: vec![staged],
            result,
        }])?
    } else {
        let mut sidecar = None;
        let mut inventory = None;
        let changes = match action {
            "write" => {
                for tag in TAGS {
                    for field in [input.get(tag), input.get("tags").and_then(|o| o.get(tag))]
                        .into_iter()
                        .flatten()
                    {
                        if let Some(value) = field.as_str() {
                            retain(
                                (value.len() as u64)
                                    .saturating_mul(12)
                                    .saturating_mul(batch as u64),
                                "tag text and output copies",
                            )?;
                        }
                    }
                }
                parse_changes(input)?
            }
            "import_sidecar" => {
                let path = require_path(input, "sidecar")?;
                let mut imported = TagChanges::new();
                let (tags, fields, before) = read_sidecar(&path, &budget)?;
                inventory = fields;
                // A scalar projection cannot express repetition, targets or
                // language variants. Rich sidecars restore the full inventory.
                for (tag, value) in tags.into_iter().filter(|_| inventory.is_none()) {
                    let change = parse_tag_value(&tag, &Value::String(value))?;
                    if matches!(change, TagChange::Set(_)) {
                        imported.insert(tag, change);
                    }
                }
                sidecar = Some((path, before));
                imported
            }
            _ => TagChanges::new(),
        };
        let fields = inventory.as_ref().or_else(|| input.get("fields"));
        if batch > 1 {
            check_batch_output_collisions(&sources, output, &options)?;
        }
        let edits = run_batch_indexed(&sources, workers, |_, source| {
            check_cancelled()?;
            let original = FileState::source(source)?;
            let times = if options.preserve_timestamps {
                let accessed = fs::metadata(source)
                    .and_then(|m| m.accessed())
                    .map_err(|e| format!("{}: {e}", source.display()))?;
                Some(
                    FileTimes::new()
                        .set_accessed(accessed)
                        .set_modified(original.modified),
                )
            } else {
                None
            };
            let (container, _) = detect_file(source, &budget)?;
            let _module = acquire_container_module(container)?;
            let mut effective = changes.clone();
            if action == "write" {
                effective.retain(|tag, _| {
                    !default_tags.contains(tag) || (fields.is_none() && container.supports(tag))
                });
            }
            reject_unsupported(container, &effective)?;
            let target = resolve_output(source, container, output, batch)?;
            refuse_existing_output(source, &target, &options)?;
            let nfo = prepare_auto_nfo(&target, &options)?;
            let (mut media, mut file) =
                StagedFile::create(&target, source == target || options.overwrite)?;
            let present = if preview || action == "strip" {
                read_tags_path(container, source, &budget)?
            } else {
                TagMap::new()
            };
            let written = if action == "strip" {
                strip_tags_stream(container, source, &mut file, &budget)?
            } else {
                apply_tags_stream(
                    container, source, &mut file, &effective, &options, &budget, fields,
                )?
            };
            file.flush()
                .map_err(|e| format!("{}: {e}", target.display()))?;
            // Validate against the *destination* extension, including brand and
            // document type, while all bytes are still in private staging.
            let (destination, length) = detect_as(&media.temporary, &target, &budget)?;
            if destination.family() == "mp4"
                && fragment_runs(source, &budget)? != fragment_runs(&media.temporary, &budget)?
            {
                return Err("The edit changed fragment sample addresses".into());
            }
            if written != length {
                return Err(format!(
                    "Expected {written} output bytes but read back {length}"
                ));
            }
            let tags = if action == "strip" {
                verify_stripped_path(destination, &media.temporary, &present, &budget)?
            } else {
                verify_written_path(destination, &media.temporary, &effective, &budget)?
            };
            if let Some(times) = times {
                file.set_times(times).map_err(|e| {
                    format!("Cannot preserve timestamps for {}: {e}", target.display())
                })?;
            }
            media.seal(file)?;
            let mut outputs = vec![media];
            let mut result = json!({
                "operation": "metadata_tag_editor", "action": action,
                "container": destination.name(), "source": source.display().to_string(),
                "output": target.display().to_string(), "output_bytes": length,
            });
            if fields.is_some() {
                result["fields"] = extended_fields(destination, &outputs[0].temporary, &budget)?;
            }
            if preview {
                result["preview"] = json!(true);
                result["before"] = tags_json(&present);
                result["after"] = tags_json(&tags);
            } else if action == "strip" {
                result["removed"] = json!(present.keys().collect::<Vec<_>>());
            } else {
                let applied: TagMap = tags
                    .iter()
                    .filter(|(tag, _)| effective.contains_key(*tag))
                    .map(|(tag, value)| (tag.clone(), value.clone()))
                    .collect();
                result["applied"] = tags_json(&applied);
                result["removed"] = json!(removed_list(&effective));
            }
            if let Some((path, _)) = &sidecar {
                result["sidecar"] = json!(path.display().to_string());
            }
            if let Some(path) = nfo {
                outputs.push(stage_sidecar(
                    &path,
                    "nfo",
                    &tags,
                    destination,
                    options.overwrite,
                    None,
                )?);
                result["nfo"] = json!(path.display().to_string());
            }
            Ok(Edit {
                imported: sidecar.clone(),
                source: source.to_owned(),
                original,
                outputs,
                result,
            })
        })
        .map_err(|error| {
            if batch > 1 {
                format!("{error}. No outputs committed.")
            } else {
                error
            }
        })?;
        if preview {
            for edit in &edits {
                edit.validate()?;
            }
            edits.into_iter().map(|edit| edit.result).collect()
        } else {
            publish_edits(edits)?
        }
    };
    if batch == 1 {
        results
            .pop()
            .ok_or_else(|| "The operation produced no result".to_owned())
    } else {
        let mut result = json!({"operation": "metadata_tag_editor", "action": action});
        result["results"] = Value::Array(results);
        if preview {
            result["preview"] = json!(true);
        }
        Ok(result)
    }
}
