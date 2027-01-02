use serde_json::{json, Value};

fn object(properties: Value, required: &[&str]) -> Value {
    json!({"type":"object","properties":properties,"required":required,"additionalProperties":false})
}

fn effect(name: &str, fields: &[(&str, Value)], default: bool) -> Value {
    let mut props = serde_json::Map::new();
    props.insert("effect".into(), json!({"const":name}));
    for (key, schema) in fields {
        props.insert((*key).into(), schema.clone());
    }
    let required = if default { vec![] } else { vec!["effect"] };
    object(Value::Object(props), &required)
}

fn filter_effects() -> Value {
    let number = json!({"type":"number"});
    let integer = json!({"type":"integer"});
    let boolean = json!({"type":"boolean"});
    let color = json!({"type":"string"});
    let sharpen = [
        ("amount", number.clone()),
        ("radius", integer.clone()),
        ("threshold", number.clone()),
    ];
    let variants = vec![
        effect("sharpen", &sharpen, true),
        effect(
            "chroma_key",
            &[
                ("key_color", color.clone()),
                ("similarity", number.clone()),
                ("smoothness", number.clone()),
                ("spill", number.clone()),
            ],
            false,
        ),
        effect(
            "luma_key",
            &[("low", number.clone()), ("high", number.clone())],
            false,
        ),
        effect(
            "color_key",
            &[
                ("key_color", color.clone()),
                ("tolerance", number.clone()),
                ("softness", number.clone()),
            ],
            false,
        ),
        effect(
            "color_correction",
            &[
                ("gamma", number.clone()),
                ("contrast", number.clone()),
                ("brightness", number.clone()),
                ("saturation", number.clone()),
                ("hue", number.clone()),
                ("opacity", number.clone()),
            ],
            false,
        ),
        effect(
            "crop_pad",
            &[
                ("crop_x", integer.clone()),
                ("crop_y", integer.clone()),
                ("crop_width", integer.clone()),
                ("crop_height", integer.clone()),
                ("pad_left", integer.clone()),
                ("pad_top", integer.clone()),
                ("pad_right", integer.clone()),
                ("pad_bottom", integer.clone()),
                ("fill_color", color.clone()),
            ],
            false,
        ),
        effect(
            "image_mask",
            &[
                ("mask_source", color.clone()),
                ("mask_mode", json!({"enum":["mask","blend"]})),
                ("opacity", number.clone()),
                ("floor", number.clone()),
                ("ceiling", number.clone()),
                ("inverted", boolean.clone()),
                ("blend", color.clone()),
            ],
            false,
        ),
        effect(
            "scroll",
            &[
                ("offset_x", integer.clone()),
                ("offset_y", integer.clone()),
                ("wrap", boolean.clone()),
                ("fill_color", color.clone()),
            ],
            false,
        ),
    ];
    json!({"type":"array","items":{"oneOf":variants}})
}

fn keyframes() -> Value {
    let vector = json!({"type":"array","items":{"type":"number"}});
    json!({"type":"array","items":object(json!({
        "frame":{"type":"integer"},
        "degrees":{"type":"number"},
        "rotation":{"anyOf":[{"type":"number"},vector.clone()]},
        "opacity":{"anyOf":[{"type":"number"},vector.clone()]},
        "position":vector,
        "scale":{"type":"array","items":{"type":"number"}},
        "crop":{"type":"array","items":{"type":"number"}},
        "easing":{"enum":["linear","hold","auto","ease_in","ease_out","ease_in_out"]}
    }), &["frame"])} )
}

fn template() -> Value {
    let point = json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2});
    let rect = json!({"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4});
    let color = json!({"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4});
    let reference = |name: &str| json!({"$ref":format!("#/$defs/{name}")});
    let shape = json!({"oneOf":[
        object(json!({"kind":{"const":"rectangle"},"rect":rect.clone()}), &["kind","rect"]),
        object(json!({"kind":{"const":"rounded_rectangle"},"rect":rect.clone(),"radius":{"type":"number"}}), &["kind","rect","radius"]),
        object(json!({"kind":{"const":"ellipse"},"center":point.clone(),"radii":point.clone()}), &["kind","center","radii"]),
        object(json!({"kind":{"const":"polygon"},"points":{"type":"array","items":point.clone()}}), &["kind","points"]),
        object(json!({"kind":{"const":"bezier"},"segments":{"type":"array","items":{"type":"array","items":point.clone(),"minItems":4,"maxItems":4}}}), &["kind","segments"])
    ]});
    let stops = json!({"type":"array","items":object(json!({"offset":{"type":"number"},"color":color.clone()}), &["offset","color"])});
    let paint = json!({"oneOf":[
        object(json!({"kind":{"const":"solid"},"color":color.clone()}), &["kind","color"]),
        object(json!({"kind":{"const":"linear"},"start":point.clone(),"end":point.clone(),"stops":stops.clone()}), &["kind","start","end"]),
        object(json!({"kind":{"const":"radial"},"center":point.clone(),"radius":{"type":"number"},"stops":stops}), &["kind","center","radius"])
    ]});
    let stroke = object(
        json!({"width":{"type":"number"},"join":{"enum":["round","bevel"]},"tolerance":{"type":"number"},"paint":reference("paint")}),
        &["width", "tolerance", "paint"],
    );
    let shadow = object(
        json!({"offset":point,"sigma":{"type":"number"},"support":{"type":"number"},"color":color.clone()}),
        &["offset", "sigma", "support", "color"],
    );
    let layer = json!({"oneOf":[
        object(json!({"kind":{"const":"shape"},"shape":reference("shape"),"fill":reference("paint"),"stroke":reference("stroke"),"shadow":reference("shadow"),"opacity":{"type":"number"}}), &["kind","shape"]),
        object(json!({"kind":{"const":"text"},"text":{"type":"string"},"font":{"type":"string"},"area":rect,"horizontal":{"enum":["left","center","right"]},"vertical":{"enum":["top","middle","bottom"]},"scale":{"type":"number"},"tracking":{"type":"number"},"line_height":{"type":"number"},"color":color,"opacity":{"type":"number"}}), &["kind","text","font"]),
        object(json!({"kind":{"const":"group"},"layers":{"type":"array","items":reference("layer")},"opacity":{"type":"number"}}), &["kind"])
    ]});
    let mut schema = object(
        json!({"format":{"const":"motion_graphics_template"},"name":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"parameters":{"type":"object","additionalProperties":{"type":"string"}},"layers":{"type":"array","items":reference("layer")}}),
        &["format", "width", "height"],
    );
    schema["$defs"] =
        json!({"shape":shape,"paint":paint,"stroke":stroke,"shadow":shadow,"layer":layer});
    schema
}

fn timeline_layer() -> Value {
    object(
        json!({
            "start_frame":{"type":"integer"},"end_frame":{"type":"integer"},
            "title":{"type":"string"},"font_size":{"type":"number"},
            "title_x":{"type":"number"},"title_y":{"type":"number"},
            "title_color":{"type":"string"},"template":template(),
            "keyframes":keyframes(),"degrees":{"type":"number"},
            "end_degrees":{"type":"number"},
            "easing":{"enum":["linear","hold","auto","ease_in","ease_out","ease_in_out"]}
        }),
        &[],
    )
}

pub(super) fn properties(name: &str, props: &mut Value) {
    match name {
        "video_filters" => props["effects"] = filter_effects(),
        "keyframe_motion" => props["keyframes"] = keyframes(),
        "interchange_atoms" => {
            props["pixel_aspect_ratio"] = object(
                json!({"horizontal":{"type":"integer"},"vertical":{"type":"integer"}}),
                &[],
            );
            props["timecode"] = object(
                json!({"rate":{"type":["number","string"]},"hours":{"type":"integer"},"minutes":{"type":"integer"},"seconds":{"type":"integer"},"frames":{"type":"integer"},"drop_frame":{"type":"boolean"}}),
                &["rate"],
            );
            props["chapters"] = json!({"type":"array","items":object(json!({"start_ms":{"type":"integer"},"label":{"type":"string"}}), &["start_ms","label"])});
        }
        "motion_graphics" => {
            props["keyframes"] = keyframes();
            props["template"] = template();
            props["layers"] = json!({"type":"array","items":timeline_layer()});
            props["position"] = json!({"anyOf":[{"type":"array","items":{"type":"number"}},object(json!({"x":{"type":"number"},"y":{"type":"number"},"z":{"type":"number"}}), &[])]});
            props["scale"] = json!({"anyOf":[{"type":"number"},{"type":"array","items":{"type":"number"}},object(json!({"x":{"type":"number"},"y":{"type":"number"},"z":{"type":"number"}}), &[])]});
        }
        _ => {}
    }
}

pub(super) fn schema_constraints(name: &str, schema: &mut Value) {
    if name == "interchange_atoms" {
        schema["allOf"] = crate::net::interchange_atoms_constraints();
    } else if name == "scene_cut" {
        schema["allOf"] = crate::net::scene_cut_constraints();
    } else if name == "beat_analysis" {
        schema["allOf"] = crate::net::beat_analysis_constraints();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_picture_contracts_are_closed() {
        let mut props = json!({});
        properties("video_filters", &mut props);
        let variants = props["effects"]["items"]["oneOf"].as_array().unwrap();
        assert_eq!(variants.len(), 8);
        assert!(variants.iter().all(|v| v["additionalProperties"] == false));
        properties("keyframe_motion", &mut props);
        assert_eq!(props["keyframes"]["items"]["additionalProperties"], false);
        properties("interchange_atoms", &mut props);
        assert_eq!(props["timecode"]["additionalProperties"], false);
        assert_eq!(props["chapters"]["items"]["additionalProperties"], false);
        let mut schema = json!({"type":"object","properties":props});
        schema_constraints("interchange_atoms", &mut schema);
        let all_of = schema["allOf"].as_array().unwrap();
        assert_eq!(all_of.len(), 2);
        assert_eq!(
            all_of[0]["not"]["required"],
            json!(["pixel_aspect_ratio"])
        );
        assert_eq!(all_of[1]["not"]["required"], json!(["timecode"]));
        assert_eq!(
            all_of[1]["not"]["anyOf"].as_array().unwrap().len(),
            crate::net::INTERCHANGE_FLAT_TIMECODE_FIELDS.len()
        );
    }
}
