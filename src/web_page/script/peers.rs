//! In-document signaling and ordered data delivery. Sessions and channels
//! are scoped to one script realm. No incoming description opens a socket.
use super::*;
pub(super) struct Peer {
    handle: V,
    channels: Vec<V>,
    remote: Option<usize>,
    closed: bool,
}
fn description(id: usize, kind: &str) -> V {
    let d = object();
    set(&d, "type", string(kind));
    // Keep the description field used by page scripts, without advertising
    // a network address, port or transport that this document cannot use.
    set(&d, "sdp", string(format!("document/{kind}/{id}")));
    d
}
fn channel(id: usize, index: usize, label: V) -> V {
    let ch = object();
    set(&ch, "label", label);
    set(&ch, "readyState", string("connecting"));
    set(&ch, "ordered", V::Bool(true));
    method(&ch, "send", move |rt, this, a| {
        if !matches!(get(this,"readyState"),V::String(s) if s=="open") {
            return Err(err("Data channel is not open"));
        }
        let remote = rt.browser.peers[id]
            .remote
            .ok_or_else(|| err("No remote peer"))?;
        let target = rt.browser.peers[remote]
            .channels
            .get(index)
            .cloned()
            .ok_or_else(|| err("No remote channel"))?;
        let data = match arg(a, 0) {
            V::Array(v) => array(v.borrow().clone()),
            v => string(rt.to_string_val(&v)),
        };
        defer(rt, move |rt| {
            if !matches!(get(&target,"readyState"),V::String(s) if s=="open") {
                return Ok(V::Undefined);
            }
            let ev = object();
            set(&ev, "data", data.clone());
            event(rt, &target, "message", ev)
        });
        Ok(V::Undefined)
    });
    method(&ch, "close", move |rt, this, _| {
        set(this, "readyState", string("closed"));
        if let Some(other) = rt.browser.peers[id]
            .remote
            .and_then(|r| rt.browser.peers[r].channels.get(index))
            .cloned()
        {
            set(&other, "readyState", string("closed"));
            event(rt, &other, "close", object())?;
        }
        event(rt, this, "close", object())
    });
    ch
}

fn pair(rt: &mut Runtime, offer: usize, answer: usize) -> EvalResult {
    let left = rt.browser.peers[offer].handle.clone();
    let right = rt.browser.peers[answer].handle.clone();
    if rt.browser.peers[answer].remote != Some(offer)
        || !matches!(get(&get(&right,"localDescription"),"type"),V::String(s) if s=="answer")
        || !matches!(get(&get(&left,"localDescription"),"type"),V::String(s) if s=="offer")
    {
        return Ok(rejected("Incomplete peer negotiation"));
    }
    rt.browser.peers[offer].remote = Some(answer);
    for handle in [&left, &right] {
        set(handle, "connectionState", string("connected"));
        set(handle, "signalingState", string("stable"));
        event(rt, handle, "connectionstatechange", object())?;
    }
    for (index, local) in rt.browser.peers[offer]
        .channels
        .clone()
        .into_iter()
        .enumerate()
    {
        let remote = channel(answer, index, get(&local, "label"));
        rt.browser.peers[answer].channels.push(remote.clone());
        let ev = object();
        set(&ev, "channel", remote.clone());
        event(rt, &right, "datachannel", ev)?;
        for ch in [&remote, &local] {
            set(ch, "readyState", string("open"));
        }
        defer(rt, move |rt| {
            event(rt, &remote, "open", object())?;
            event(rt, &local, "open", object())
        });
    }
    Ok(promise(V::Undefined))
}

pub(super) fn connection(rt: &mut Runtime, _: &V, _: &[V]) -> EvalResult {
    let id = rt.browser.peers.len();
    let o = object();
    set(&o, "signalingState", string("stable"));
    set(&o, "connectionState", string("new"));
    set(&o, "localDescription", V::Null);
    set(&o, "remoteDescription", V::Null);
    rt.browser.peers.push(Peer {
        handle: o.clone(),
        channels: Vec::new(),
        remote: None,
        closed: false,
    });
    method(&o, "createDataChannel", move |rt, _, a| {
        let label = string(rt.to_string_val(&arg(a, 0)));
        let peer = &mut rt.browser.peers[id];
        if peer.closed || peer.remote.is_some() {
            return Err(err("Create data channels before negotiation"));
        }
        let ch = channel(id, peer.channels.len(), label);
        peer.channels.push(ch.clone());
        Ok(ch)
    });
    for (name, kind) in [("createOffer", "offer"), ("createAnswer", "answer")] {
        method(&o, name, move |rt, _, _| {
            let p = &rt.browser.peers[id];
            if p.closed || (kind == "answer" && p.remote.is_none()) {
                return Ok(rejected("Invalid signaling state"));
            }
            Ok(promise(description(id, kind)))
        });
    }
    for (name, local) in [
        ("setLocalDescription", true),
        ("setRemoteDescription", false),
    ] {
        method(&o, name, move |rt, this, a| {
            let d = if local && a.is_empty() {
                description(
                    id,
                    if rt.browser.peers[id].remote.is_some() {
                        "answer"
                    } else {
                        "offer"
                    },
                )
            } else {
                arg(a, 0)
            };
            let kind = rt.to_string_val(&get(&d, "type"));
            let sdp = rt.to_string_val(&get(&d, "sdp"));
            let Some(other) = sdp
                .strip_prefix("document/")
                .and_then(|rest| rest.strip_prefix(&kind))
                .and_then(|rest| rest.strip_prefix('/'))
                .and_then(|value| value.parse::<usize>().ok())
            else {
                return Ok(rejected("Expected an in-document channel description"));
            };
            if !matches!(kind.as_str(), "offer" | "answer")
                || local != (other == id)
                || rt.browser.peers[id].closed
                || rt.browser.peers.get(other).is_none_or(|p| p.closed)
                || !strict_eq(&get(&description(other, &kind), "sdp"), &get(&d, "sdp"))
            {
                return Ok(rejected("Peer description outside this document session"));
            }
            if local {
                set(this, "localDescription", d);
                set(
                    this,
                    "signalingState",
                    string(if kind == "offer" {
                        "have-local-offer"
                    } else {
                        "stable"
                    }),
                );
            } else {
                set(this, "remoteDescription", d);
                if kind == "answer" {
                    return pair(rt, id, other);
                }
                rt.browser.peers[id].remote = Some(other);
                set(this, "signalingState", string("have-remote-offer"));
            }
            Ok(promise(V::Undefined))
        });
    }
    method(&o, "close", move |rt, this, _| {
        rt.browser.peers[id].closed = true;
        set(this, "connectionState", string("closed"));
        set(this, "signalingState", string("closed"));
        for c in rt.browser.peers[id].channels.clone() {
            rt.call_value(&get(&c, "close"), &c, &[])?;
        }
        Ok(V::Undefined)
    });
    Ok(o)
}
