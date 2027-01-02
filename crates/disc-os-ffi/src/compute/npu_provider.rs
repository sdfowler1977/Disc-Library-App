//! QNN provider negotiation over the provider list a loaded library
//! exposes. Selection is version negotiation, not position: every provider
//! the DLL returns is inspected and the highest compatible HTP provider
//! wins, so a library shipping several backends or several interface
//! generations still resolves to the one this graph layer speaks.

/// QNN backend IDs. Six is the HTP backend; zero is the SDK's null id,
/// which the interface contract allows only when a library exposes exactly
/// one provider.
const HTP_BACKEND_ID: u32 = 6;
const SINGLE_PROVIDER_BACKEND_ID: u32 = 0;
/// The core API major version this graph layer speaks.
const CORE_API_MAJOR: u32 = 2;

/// One provider's stable header, copied out of the provider table before
/// selection so the choice can be made and tested independently of the
/// live library.
#[derive(Clone, Copy)]
pub(super) struct Header {
    pub(super) backend_id: u32,
    pub(super) versions: [u32; 6],
}

/// A candidate provider with its position in the list the DLL returned.
pub(super) struct Candidate {
    pub(super) index: usize,
    pub(super) header: Header,
}

/// Choose the highest compatible HTP provider: backend six, or backend
/// zero when the DLL reported exactly one provider, with a core API major
/// of two. Among those, the highest core minor and patch beats any backend
/// build, then the backend major, minor and patch, so a higher core API
/// generation always wins. Ties keep the first provider the DLL listed.
/// Returns the winner's position in the DLL's provider list, which may
/// differ from its position in `candidates` when the table contains NULLs.
/// `reported` is the provider count the DLL stated, which may exceed the
/// number of live entries.
pub(super) fn negotiate(candidates: &[Candidate], reported: u32) -> Option<usize> {
    let mut best: Option<(usize, [u32; 5])> = None;
    for candidate in candidates {
        let header = &candidate.header;
        let compatible = header.backend_id == HTP_BACKEND_ID
            || (header.backend_id == SINGLE_PROVIDER_BACKEND_ID && reported == 1);
        if !compatible || header.versions[0] != CORE_API_MAJOR {
            continue;
        }
        let key = [
            header.versions[1],
            header.versions[2],
            header.versions[3],
            header.versions[4],
            header.versions[5],
        ];
        match best {
            Some((_, current)) if key <= current => {}
            _ => best = Some((candidate.index, key)),
        }
    }
    best.map(|(index, _)| index)
}

