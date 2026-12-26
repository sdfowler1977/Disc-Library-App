//! OS-native HTTPS client transport.
//!
//! Windows reaches the peer through the operating system HTTP client and Linux
//! through the system TLS library, both through link-time bindings. No TLS
//! implementation is bundled and no external program is started, so an
//! encrypted peer needs nothing beyond the operating system it runs on.
//!
//! Both paths verify the peer certificate against the operating system trust
//! store, name the host being verified, and stop at the connect timeout, the
//! answer timeout and the answer size the caller supplies.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// One encrypted request.
pub struct Request<'a> {
    /// The HTTP method.
    pub verb: &'a str,
    /// The host named for verification and sent in the Host header.
    pub host: &'a str,
    /// The TCP port.
    pub port: u16,
    /// The request target, starting with '/'.
    pub path: &'a str,
    /// Extra request headers.
    pub headers: &'a [(&'a str, &'a str)],
    /// The request body.
    pub body: &'a [u8],
    /// Time allowed to open the connection.
    pub connect_timeout: Duration,
    /// Time allowed for the peer to answer.
    pub timeout: Duration,
    /// Largest accepted answer body.
    pub max_reply: usize,
}

/// The answer to one request.
#[derive(Debug)]
pub struct Reply {
    /// The HTTP status code.
    pub code: u16,
    /// HTTP response headers as `(name, value)` pairs.
    pub headers: Vec<(String, String)>,
    /// The response body.
    pub body: Vec<u8>,
}

impl Reply {
    /// Look up the first response header matching `name` (ASCII case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Whether this build can open an encrypted connection.
pub fn available() -> bool {
    cfg!(any(windows, target_os = "linux"))
}

/// Send one request over an encrypted connection and read the answer.
pub fn send(request: &Request<'_>) -> Result<Reply, String> {
    let never = AtomicBool::new(false);
    send_cancellable(request, &never)
}

/// Send one request over an encrypted connection and read the answer, aborting
/// promptly when `cancel` becomes true.
pub fn send_cancellable(request: &Request<'_>, cancel: &AtomicBool) -> Result<Reply, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    #[cfg(windows)]
    {
        winhttp::send_cancellable(request, cancel)
    }
    #[cfg(target_os = "linux")]
    {
        system_tls::send_cancellable(request, cancel)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (request, cancel);
        Err("The encrypted transport is not available in this build".into())
    }
}

/// An OS-native TLS 1.2/1.3 client stream over TCP with SNI and system Root CA
/// verification (Schannel on Windows, system `libssl` on Linux). Used for
/// encrypted live streaming protocols such as `rtmps://`.
pub struct TlsStream {
    #[cfg(windows)]
    inner: win_schannel::SchannelStream,
    #[cfg(target_os = "linux")]
    inner: system_tls::LinuxTlsStream,
    #[cfg(not(any(windows, target_os = "linux")))]
    _unsupported: (),
}

impl TlsStream {
    /// Open a TCP connection to `host:port` and complete a verified TLS
    /// handshake using the operating system's native TLS stack and trust store.
    pub fn connect(
        host: &str,
        port: u16,
        timeout: Duration,
        low_latency: bool,
    ) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self {
                inner: win_schannel::SchannelStream::connect(host, port, timeout, low_latency)?,
            })
        }
        #[cfg(target_os = "linux")]
        {
            Ok(Self {
                inner: system_tls::LinuxTlsStream::connect(host, port, timeout, low_latency)?,
            })
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (host, port, timeout, low_latency);
            Err("Native TLS stream is not available in this build".into())
        }
    }

    /// Gracefully send a TLS close_notify and shut down the send half of the
    /// underlying TCP connection.
    pub fn shutdown(&mut self) {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.inner.shutdown();
        }
    }
}

impl std::io::Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.inner.read(buf)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = buf;
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "Native TLS stream is not available in this build",
            ))
        }
    }
}

impl std::io::Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.inner.write(buf)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = buf;
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "Native TLS stream is not available in this build",
            ))
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.inner.flush()
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            Ok(())
        }
    }
}

#[cfg(windows)]
mod win_schannel {
    use std::ffi::c_void;
    use std::io::{self, Read, Write};
    use std::net::{Shutdown, TcpStream, ToSocketAddrs};
    use std::ptr;
    use std::time::Duration;

    type SecurityStatus = i32;

    const SEC_E_OK: SecurityStatus = 0;
    const SEC_I_CONTINUE_NEEDED: SecurityStatus = 0x0009_0312;
    const SEC_I_COMPLETE_NEEDED: SecurityStatus = 0x0009_0313;
    const SEC_I_COMPLETE_AND_CONTINUE: SecurityStatus = 0x0009_0314;
    const SEC_I_CONTEXT_EXPIRED: SecurityStatus = 0x0009_0317;
    const SEC_I_RENEGOTIATE: SecurityStatus = 0x0009_0321;
    const SEC_E_INCOMPLETE_MESSAGE: SecurityStatus = 0x8009_0318u32 as i32;

    const SECPKG_CRED_OUTBOUND: u32 = 2;
    const SECURITY_NATIVE_DREP: u32 = 0x0000_0010;
    const SECPKG_ATTR_STREAM_SIZES: u32 = 4;
    const SECPKG_ATTR_REMOTE_CERT_CONTEXT: u32 = 0x53;

    const SCHANNEL_CRED_VERSION: u32 = 4;
    const SCH_CRED_MANUAL_CRED_VALIDATION: u32 = 0x0000_0008;
    const SCH_CRED_NO_DEFAULT_CREDS: u32 = 0x0000_0010;
    const SCH_CRED_AUTO_CRED_VALIDATION: u32 = 0x0000_0020;
    const SCH_USE_STRONG_CRYPTO: u32 = 0x0040_0000;
    const SCHANNEL_SHUTDOWN: u32 = 1;

    const X509_AND_PKCS7_ASN_ENCODING: u32 = 0x0001_0001;
    const CERT_STORE_PROV_MEMORY: usize = 2;
    const CERT_STORE_ADD_ALWAYS: u32 = 4;
    const CERT_CHAIN_POLICY_SSL: usize = 4;
    const AUTHTYPE_SERVER: u32 = 2;

    #[repr(C)]
    struct CertChainEngineConfig {
        cb_size: u32,
        h_restricted_root: *mut c_void,
        h_restricted_trust: *mut c_void,
        h_restricted_other: *mut c_void,
        c_additional_store: u32,
        rgh_additional_store: *mut *mut c_void,
        dw_flags: u32,
        dw_url_retrieval_timeout: u32,
        maximum_cached_certificates: u32,
        cycle_detection_modulus: u32,
        h_exclusive_root: *mut c_void,
        h_exclusive_trusted_people: *mut c_void,
        dw_exclusive_flags: u32,
    }

    #[repr(C)]
    struct CertEnhkeyUsage {
        c_usage_identifier: u32,
        rgpsz_usage_identifier: *mut *const i8,
    }

    #[repr(C)]
    struct CertUsageMatch {
        dw_type: u32,
        usage: CertEnhkeyUsage,
    }

    #[repr(C)]
    struct CertChainPara {
        cb_size: u32,
        requested_usage: CertUsageMatch,
    }

    #[repr(C)]
    struct SslExtraCertChainPolicyPara {
        cb_struct: u32,
        dw_auth_type: u32,
        fdw_checks: u32,
        pwsz_server_name: *const u16,
    }

    #[repr(C)]
    struct CertChainPolicyPara {
        cb_size: u32,
        dw_flags: u32,
        pv_extra_policy_para: *mut c_void,
    }

    #[repr(C)]
    struct CertChainPolicyStatus {
        cb_size: u32,
        dw_error: u32,
        l_chain_index: i32,
        l_element_index: i32,
        pv_extra_policy_status: *mut c_void,
    }

    #[link(name = "crypt32")]
    extern "system" {
        fn CertOpenStore(
            store_provider: *const c_void,
            encoding_type: u32,
            crypt_prov: usize,
            flags: u32,
            para: *const c_void,
        ) -> *mut c_void;
        fn CertCloseStore(cert_store: *mut c_void, flags: u32) -> i32;
        fn CertAddEncodedCertificateToStore(
            cert_store: *mut c_void,
            cert_encoding_type: u32,
            cert_encoded: *const u8,
            cert_encoded_len: u32,
            add_disposition: u32,
            cert_context: *mut *const c_void,
        ) -> i32;
        fn CertCreateCertificateChainEngine(
            config: *const CertChainEngineConfig,
            chain_engine: *mut *mut c_void,
        ) -> i32;
        fn CertFreeCertificateChainEngine(chain_engine: *mut c_void);
        fn CertGetCertificateChain(
            chain_engine: *mut c_void,
            cert_context: *const c_void,
            time: *const c_void,
            additional_store: *mut c_void,
            chain_para: *const CertChainPara,
            flags: u32,
            reserved: *mut c_void,
            chain_context: *mut *const c_void,
        ) -> i32;
        fn CertFreeCertificateChain(chain_context: *const c_void);
        fn CertVerifyCertificateChainPolicy(
            policy_oid: *const c_void,
            chain_context: *const c_void,
            policy_para: *const CertChainPolicyPara,
            policy_status: *mut CertChainPolicyStatus,
        ) -> i32;
        fn CertFreeCertificateContext(cert_context: *const c_void) -> i32;
    }

    fn decode_pem_certificates(pem: &str) -> Result<Vec<Vec<u8>>, String> {
        let mut out = Vec::new();
        let mut in_block = false;
        let mut b64 = String::new();
        for raw_line in pem.lines() {
            let line = raw_line.trim();
            if line == "-----BEGIN CERTIFICATE-----" {
                in_block = true;
                b64.clear();
            } else if line == "-----END CERTIFICATE-----" {
                if in_block {
                    out.push(decode_b64_simple(&b64)?);
                    b64.clear();
                    in_block = false;
                }
            } else if in_block {
                b64.push_str(line);
            }
        }
        if out.is_empty() {
            return Err("No PEM CERTIFICATE blocks found in SSL_CERT_FILE".into());
        }
        Ok(out)
    }

    fn decode_b64_simple(input: &str) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(input.len() * 3 / 4);
        let mut vals = [0u8; 4];
        let mut n = 0usize;
        let mut pad = 0usize;
        for b in input.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            let v = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' => {
                    pad += 1;
                    0
                }
                _ => return Err("Invalid base64 character in PEM certificate".into()),
            };
            vals[n] = v;
            n += 1;
            if n == 4 {
                out.push((vals[0] << 2) | (vals[1] >> 4));
                if pad < 2 {
                    out.push((vals[1] << 4) | (vals[2] >> 2));
                }
                if pad < 1 {
                    out.push((vals[2] << 6) | vals[3]);
                }
                n = 0;
                pad = 0;
            }
        }
        if n != 0 {
            return Err("Truncated base64 block in PEM certificate".into());
        }
        Ok(out)
    }

    fn load_custom_ca_from_env() -> Result<Option<Vec<Vec<u8>>>, String> {
        let Some(path) = std::env::var_os("SSL_CERT_FILE").filter(|v| !v.is_empty()) else {
            return Ok(None);
        };
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Cannot read SSL_CERT_FILE {}: {e}", std::path::Path::new(&path).display()))?;
        decode_pem_certificates(&text).map(Some)
    }

    fn verify_peer_cert_against_ca_ders(
        ctx: &mut SecHandle,
        target_wide: &[u16],
        ca_ders: &[Vec<u8>],
    ) -> Result<(), String> {
        let mut peer_cert: *const c_void = ptr::null();
        // SAFETY: ctx is an active Schannel context and peer_cert receives a PCCERT_CONTEXT.
        let qst = unsafe {
            QueryContextAttributesW(
                ctx,
                SECPKG_ATTR_REMOTE_CERT_CONTEXT,
                (&mut peer_cert as *mut *const c_void).cast(),
            )
        };
        if qst != SEC_E_OK || peer_cert.is_null() {
            return Err(format!(
                "Could not obtain peer certificate for verification (0x{:08X})",
                qst as u32
            ));
        }

        // SAFETY: CERT_STORE_PROV_MEMORY opens an empty in-memory certificate store.
        let store = unsafe {
            CertOpenStore(
                CERT_STORE_PROV_MEMORY as *const c_void,
                0,
                0,
                0,
                ptr::null(),
            )
        };
        if store.is_null() {
            unsafe {
                CertFreeCertificateContext(peer_cert);
            }
            return Err("Could not allocate Windows in-memory certificate store".into());
        }

        for der in ca_ders {
            // SAFETY: store is valid and der points to der.len() DER-encoded X.509 bytes.
            let added = unsafe {
                CertAddEncodedCertificateToStore(
                    store,
                    X509_AND_PKCS7_ASN_ENCODING,
                    der.as_ptr(),
                    der.len() as u32,
                    CERT_STORE_ADD_ALWAYS,
                    ptr::null_mut(),
                )
            };
            if added == 0 {
                unsafe {
                    CertCloseStore(store, 0);
                    CertFreeCertificateContext(peer_cert);
                }
                return Err("Could not load CA certificate from SSL_CERT_FILE".into());
            }
        }

        let engine_cfg = CertChainEngineConfig {
            cb_size: std::mem::size_of::<CertChainEngineConfig>() as u32,
            h_restricted_root: ptr::null_mut(),
            h_restricted_trust: ptr::null_mut(),
            h_restricted_other: ptr::null_mut(),
            c_additional_store: 0,
            rgh_additional_store: ptr::null_mut(),
            dw_flags: 0,
            dw_url_retrieval_timeout: 0,
            maximum_cached_certificates: 0,
            cycle_detection_modulus: 0,
            h_exclusive_root: store,
            h_exclusive_trusted_people: ptr::null_mut(),
            dw_exclusive_flags: 0,
        };
        let mut engine: *mut c_void = ptr::null_mut();
        // SAFETY: engine_cfg matches Windows CERT_CHAIN_ENGINE_CONFIG with exact cb_size.
        let eng_ok = unsafe { CertCreateCertificateChainEngine(&engine_cfg, &mut engine) };
        if eng_ok == 0 || engine.is_null() {
            unsafe {
                CertCloseStore(store, 0);
                CertFreeCertificateContext(peer_cert);
            }
            return Err("Could not create custom certificate chain engine".into());
        }

        let chain_para = CertChainPara {
            cb_size: std::mem::size_of::<CertChainPara>() as u32,
            requested_usage: CertUsageMatch {
                dw_type: 0,
                usage: CertEnhkeyUsage {
                    c_usage_identifier: 0,
                    rgpsz_usage_identifier: ptr::null_mut(),
                },
            },
        };
        let mut chain_ctx: *const c_void = ptr::null();
        // SAFETY: engine, peer_cert, and chain_para are valid for the call.
        let chain_ok = unsafe {
            CertGetCertificateChain(
                engine,
                peer_cert,
                ptr::null(),
                ptr::null_mut(),
                &chain_para,
                0,
                ptr::null_mut(),
                &mut chain_ctx,
            )
        };
        if chain_ok == 0 || chain_ctx.is_null() {
            unsafe {
                CertFreeCertificateChainEngine(engine);
                CertCloseStore(store, 0);
                CertFreeCertificateContext(peer_cert);
            }
            return Err("The peer certificate chain could not be built".into());
        }

        let mut ssl_extra = SslExtraCertChainPolicyPara {
            cb_struct: std::mem::size_of::<SslExtraCertChainPolicyPara>() as u32,
            dw_auth_type: AUTHTYPE_SERVER,
            fdw_checks: 0,
            pwsz_server_name: target_wide.as_ptr(),
        };
        let policy_para = CertChainPolicyPara {
            cb_size: std::mem::size_of::<CertChainPolicyPara>() as u32,
            dw_flags: 0,
            pv_extra_policy_para: (&mut ssl_extra as *mut SslExtraCertChainPolicyPara).cast(),
        };
        let mut policy_status = CertChainPolicyStatus {
            cb_size: std::mem::size_of::<CertChainPolicyStatus>() as u32,
            dw_error: 0,
            l_chain_index: 0,
            l_element_index: 0,
            pv_extra_policy_status: ptr::null_mut(),
        };
        // SAFETY: chain_ctx, policy_para, ssl_extra, and policy_status remain live during verification.
        let verified = unsafe {
            CertVerifyCertificateChainPolicy(
                CERT_CHAIN_POLICY_SSL as *const c_void,
                chain_ctx,
                &policy_para,
                &mut policy_status,
            )
        };
        unsafe {
            CertFreeCertificateChain(chain_ctx);
            CertFreeCertificateChainEngine(engine);
            CertCloseStore(store, 0);
            CertFreeCertificateContext(peer_cert);
        }
        if verified == 0 || policy_status.dw_error != 0 {
            return Err(format!(
                "The peer certificate is not trusted (0x{:08X})",
                policy_status.dw_error
            ));
        }
        Ok(())
    }

    const ISC_REQ_REPLAY_DETECT: u32 = 0x0000_0004;
    const ISC_REQ_SEQUENCE_DETECT: u32 = 0x0000_0008;
    const ISC_REQ_CONFIDENTIALITY: u32 = 0x0000_0010;
    const ISC_REQ_ALLOC_MEMORY: u32 = 0x0000_0100;
    const ISC_REQ_EXTENDED_ERROR: u32 = 0x0000_4000;
    const ISC_REQ_STREAM: u32 = 0x0000_8000;

    const SECBUFFER_VERSION: u32 = 0;
    const SECBUFFER_EMPTY: u32 = 0;
    const SECBUFFER_DATA: u32 = 1;
    const SECBUFFER_TOKEN: u32 = 2;
    const SECBUFFER_EXTRA: u32 = 5;
    const SECBUFFER_STREAM_TRAILER: u32 = 6;
    const SECBUFFER_STREAM_HEADER: u32 = 7;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct SecHandle {
        dw_lower: usize,
        dw_upper: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SecBuffer {
        cb_buffer: u32,
        buffer_type: u32,
        pv_buffer: *mut c_void,
    }

    impl SecBuffer {
        const fn empty() -> Self {
            Self {
                cb_buffer: 0,
                buffer_type: SECBUFFER_EMPTY,
                pv_buffer: ptr::null_mut(),
            }
        }
    }

    #[repr(C)]
    struct SecBufferDesc {
        ul_version: u32,
        c_buffers: u32,
        p_buffers: *mut SecBuffer,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct SecPkgContextStreamSizes {
        cb_header: u32,
        cb_trailer: u32,
        cb_maximum_message: u32,
        c_buffers: u32,
        cb_block_size: u32,
    }

    #[repr(C)]
    struct SchannelCred {
        dw_version: u32,
        c_creds: u32,
        pa_cred: *const c_void,
        h_root_store: *const c_void,
        c_mappers: u32,
        aph_mappers: *const c_void,
        c_supported_algs: u32,
        palg_supported_algs: *const u32,
        grbit_enabled_protocols: u32,
        dw_minimum_cipher_strength: u32,
        dw_maximum_cipher_strength: u32,
        dw_session_lifespan: u32,
        dw_flags: u32,
        dw_cred_format: u32,
    }

    #[link(name = "secur32")]
    extern "system" {
        fn AcquireCredentialsHandleW(
            principal: *const u16,
            package: *const u16,
            credential_use: u32,
            logon_id: *const c_void,
            auth_data: *mut c_void,
            get_key_fn: *const c_void,
            get_key_arg: *const c_void,
            credential: *mut SecHandle,
            expiry: *mut i64,
        ) -> SecurityStatus;

        fn InitializeSecurityContextW(
            credential: *mut SecHandle,
            context: *mut SecHandle,
            target_name: *const u16,
            context_req: u32,
            reserved1: u32,
            target_data_rep: u32,
            input: *mut SecBufferDesc,
            reserved2: u32,
            new_context: *mut SecHandle,
            output: *mut SecBufferDesc,
            context_attr: *mut u32,
            expiry: *mut i64,
        ) -> SecurityStatus;

        fn CompleteAuthToken(
            context: *mut SecHandle,
            token: *mut SecBufferDesc,
        ) -> SecurityStatus;

        fn QueryContextAttributesW(
            context: *mut SecHandle,
            attribute: u32,
            buffer: *mut c_void,
        ) -> SecurityStatus;

        fn EncryptMessage(
            context: *mut SecHandle,
            f_qop: u32,
            message: *mut SecBufferDesc,
            message_seq_no: u32,
        ) -> SecurityStatus;

        fn DecryptMessage(
            context: *mut SecHandle,
            message: *mut SecBufferDesc,
            message_seq_no: u32,
            pf_qop: *mut u32,
        ) -> SecurityStatus;

        fn ApplyControlToken(
            context: *mut SecHandle,
            input: *mut SecBufferDesc,
        ) -> SecurityStatus;

        fn FreeContextBuffer(context_buffer: *mut c_void) -> SecurityStatus;
        fn DeleteSecurityContext(context: *mut SecHandle) -> SecurityStatus;
        fn FreeCredentialsHandle(credential: *mut SecHandle) -> SecurityStatus;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub(super) struct SchannelStream {
        socket: TcpStream,
        cred: SecHandle,
        ctx: SecHandle,
        has_ctx: bool,
        sizes: SecPkgContextStreamSizes,
        enc_in: Vec<u8>,
        dec_out: Vec<u8>,
        dec_pos: usize,
        eof: bool,
        target_wide: Vec<u16>,
    }

    impl SchannelStream {
        pub(super) fn connect(
            host: &str,
            port: u16,
            timeout: Duration,
            low_latency: bool,
        ) -> Result<Self, String> {
            let clean_host = host.trim_start_matches('[').trim_end_matches(']');
            let addrs: Vec<_> = (clean_host, port)
                .to_socket_addrs()
                .map_err(|e| format!("Could not resolve {host}:{port}: {e}"))?
                .collect();
            if addrs.is_empty() {
                return Err(format!(
                    "The TLS endpoint {host}:{port} resolved to nothing"
                ));
            }
            let deadline = std::time::Instant::now() + timeout;
            let mut last_err = None;
            let mut connected = None;
            for (idx, addr) in addrs.iter().enumerate() {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let left = (addrs.len() - idx) as u32;
                let attempt_timeout = (remaining / left)
                    .max(std::time::Duration::from_millis(250))
                    .min(remaining);
                match TcpStream::connect_timeout(addr, attempt_timeout) {
                    Ok(s) => {
                        connected = Some(s);
                        break;
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            let socket = connected.ok_or_else(|| {
                let msg = last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "timed out".to_owned());
                format!("Could not reach {host}:{port}: {msg}")
            })?;
            let _ = socket.set_nodelay(low_latency);
            socket
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("Could not set TLS read timeout: {e}"))?;
            socket
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("Could not set TLS write timeout: {e}"))?;

            let custom_ca = load_custom_ca_from_env()?;
            let validation_flag = if custom_ca.is_some() {
                SCH_CRED_MANUAL_CRED_VALIDATION
            } else {
                SCH_CRED_AUTO_CRED_VALIDATION
            };
            let pkg = wide("Microsoft Unified Security Protocol Provider");
            let mut cred_data = SchannelCred {
                dw_version: SCHANNEL_CRED_VERSION,
                c_creds: 0,
                pa_cred: ptr::null(),
                h_root_store: ptr::null(),
                c_mappers: 0,
                aph_mappers: ptr::null(),
                c_supported_algs: 0,
                palg_supported_algs: ptr::null(),
                grbit_enabled_protocols: 0, // OS default (TLS 1.2 + TLS 1.3)
                dw_minimum_cipher_strength: 0,
                dw_maximum_cipher_strength: 0,
                dw_session_lifespan: 0,
                dw_flags: SCH_CRED_NO_DEFAULT_CREDS | validation_flag | SCH_USE_STRONG_CRYPTO,
                dw_cred_format: 0,
            };
            let mut cred = SecHandle::default();
            let mut expiry = 0i64;
            // SAFETY: SchannelCred layout matches Windows SDK schannel.h; package is NUL-terminated UTF-16.
            let status = unsafe {
                AcquireCredentialsHandleW(
                    ptr::null(),
                    pkg.as_ptr(),
                    SECPKG_CRED_OUTBOUND,
                    ptr::null(),
                    (&mut cred_data as *mut SchannelCred).cast(),
                    ptr::null(),
                    ptr::null(),
                    &mut cred,
                    &mut expiry,
                )
            };
            if status != SEC_E_OK {
                return Err(format!(
                    "Windows Schannel credential init failed (0x{:08X})",
                    status as u32
                ));
            }

            let mut stream = Self {
                socket,
                cred,
                ctx: SecHandle::default(),
                has_ctx: false,
                sizes: SecPkgContextStreamSizes::default(),
                enc_in: Vec::with_capacity(16 * 1024),
                dec_out: Vec::new(),
                dec_pos: 0,
                eof: false,
                target_wide: wide(clean_host),
            };
            stream.handshake(true)?;
            if let Some(ca_ders) = custom_ca.as_deref() {
                verify_peer_cert_against_ca_ders(&mut stream.ctx, &stream.target_wide, ca_ders)?;
            }
            stream.query_sizes()?;
            Ok(stream)
        }

        fn handshake(&mut self, initial: bool) -> Result<(), String> {
            let flags = ISC_REQ_SEQUENCE_DETECT
                | ISC_REQ_REPLAY_DETECT
                | ISC_REQ_CONFIDENTIALITY
                | ISC_REQ_EXTENDED_ERROR
                | ISC_REQ_ALLOC_MEMORY
                | ISC_REQ_STREAM;
            let mut first = initial;
            loop {
                let mut out_bufs = [SecBuffer {
                    cb_buffer: 0,
                    buffer_type: SECBUFFER_TOKEN,
                    pv_buffer: ptr::null_mut(),
                }];
                let mut out_desc = SecBufferDesc {
                    ul_version: SECBUFFER_VERSION,
                    c_buffers: 1,
                    p_buffers: out_bufs.as_mut_ptr(),
                };
                let mut in_bufs = [
                    SecBuffer {
                        cb_buffer: self.enc_in.len() as u32,
                        buffer_type: SECBUFFER_TOKEN,
                        pv_buffer: if self.enc_in.is_empty() {
                            ptr::null_mut()
                        } else {
                            self.enc_in.as_mut_ptr().cast()
                        },
                    },
                    SecBuffer::empty(),
                ];
                let mut in_desc = SecBufferDesc {
                    ul_version: SECBUFFER_VERSION,
                    c_buffers: 2,
                    p_buffers: in_bufs.as_mut_ptr(),
                };
                let mut attrs = 0u32;
                let mut expiry = 0i64;
                let (ctx_in, in_ptr) = if first {
                    (ptr::null_mut(), ptr::null_mut())
                } else {
                    (&mut self.ctx as *mut SecHandle, &mut in_desc as *mut SecBufferDesc)
                };
                // SAFETY: handles and descriptor arrays remain live for the duration of the call.
                let status = unsafe {
                    InitializeSecurityContextW(
                        &mut self.cred,
                        ctx_in,
                        self.target_wide.as_ptr(),
                        flags,
                        0,
                        SECURITY_NATIVE_DREP,
                        in_ptr,
                        0,
                        &mut self.ctx,
                        &mut out_desc,
                        &mut attrs,
                        &mut expiry,
                    )
                };
                if first && (status == SEC_E_OK || status == SEC_I_CONTINUE_NEEDED) {
                    self.has_ctx = true;
                    first = false;
                }
                if status == SEC_I_COMPLETE_NEEDED || status == SEC_I_COMPLETE_AND_CONTINUE {
                    // SAFETY: self.ctx is established and out_desc is valid.
                    unsafe {
                        let _ = CompleteAuthToken(&mut self.ctx, &mut out_desc);
                    }
                }
                if !out_bufs[0].pv_buffer.is_null() && out_bufs[0].cb_buffer > 0 {
                    // SAFETY: Schannel allocated cb_buffer bytes at pv_buffer.
                    let token = unsafe {
                        std::slice::from_raw_parts(
                            out_bufs[0].pv_buffer.cast::<u8>(),
                            out_bufs[0].cb_buffer as usize,
                        )
                    };
                    let write_res = self.socket.write_all(token);
                    // SAFETY: buffer came from ISC_REQ_ALLOC_MEMORY.
                    unsafe {
                        FreeContextBuffer(out_bufs[0].pv_buffer);
                    }
                    write_res.map_err(|e| format!("TLS handshake write failed: {e}"))?;
                } else if !out_bufs[0].pv_buffer.is_null() {
                    unsafe {
                        FreeContextBuffer(out_bufs[0].pv_buffer);
                    }
                }

                if status == SEC_E_INCOMPLETE_MESSAGE {
                    self.read_more_encrypted()?;
                    continue;
                }

                // Retain any trailing unconsumed TLS bytes in self.enc_in.
                if !first {
                    if in_bufs[1].buffer_type == SECBUFFER_EXTRA && in_bufs[1].cb_buffer > 0 {
                        let extra = in_bufs[1].cb_buffer as usize;
                        let keep_from = self.enc_in.len().saturating_sub(extra);
                        self.enc_in.drain(..keep_from);
                    } else {
                        self.enc_in.clear();
                    }
                }

                match status {
                    SEC_E_OK => return Ok(()),
                    SEC_I_CONTINUE_NEEDED | SEC_I_COMPLETE_AND_CONTINUE => {
                        if self.enc_in.is_empty() {
                            self.read_more_encrypted()?;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "Windows Schannel TLS handshake failed (0x{:08X})",
                            status as u32
                        ));
                    }
                }
            }
        }

        fn query_sizes(&mut self) -> Result<(), String> {
            // SAFETY: self.ctx is an active Schannel context and self.sizes matches SecPkgContext_StreamSizes.
            let status = unsafe {
                QueryContextAttributesW(
                    &mut self.ctx,
                    SECPKG_ATTR_STREAM_SIZES,
                    (&mut self.sizes as *mut SecPkgContextStreamSizes).cast(),
                )
            };
            if status != SEC_E_OK {
                return Err(format!(
                    "Schannel QueryContextAttributesW failed (0x{:08X})",
                    status as u32
                ));
            }
            Ok(())
        }

        fn read_more_encrypted(&mut self) -> Result<usize, String> {
            let mut tmp = [0u8; 16 * 1024];
            let n = self
                .socket
                .read(&mut tmp)
                .map_err(|e| format!("TLS socket read failed: {e}"))?;
            if n == 0 {
                return Err("TLS peer closed connection during handshake".into());
            }
            self.enc_in.extend_from_slice(&tmp[..n]);
            Ok(n)
        }

        pub(super) fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            loop {
                if self.dec_pos < self.dec_out.len() {
                    let avail = self.dec_out.len() - self.dec_pos;
                    let n = avail.min(buf.len());
                    buf[..n].copy_from_slice(&self.dec_out[self.dec_pos..self.dec_pos + n]);
                    self.dec_pos += n;
                    if self.dec_pos == self.dec_out.len() {
                        self.dec_out.clear();
                        self.dec_pos = 0;
                    }
                    return Ok(n);
                }
                if self.eof {
                    return Ok(0);
                }
                if self.enc_in.is_empty() {
                    let mut tmp = [0u8; 16 * 1024];
                    let n = self.socket.read(&mut tmp)?;
                    if n == 0 {
                        self.eof = true;
                        return Ok(0);
                    }
                    self.enc_in.extend_from_slice(&tmp[..n]);
                }

                let mut bufs = [
                    SecBuffer {
                        cb_buffer: self.enc_in.len() as u32,
                        buffer_type: SECBUFFER_DATA,
                        pv_buffer: self.enc_in.as_mut_ptr().cast(),
                    },
                    SecBuffer::empty(),
                    SecBuffer::empty(),
                    SecBuffer::empty(),
                ];
                let mut desc = SecBufferDesc {
                    ul_version: SECBUFFER_VERSION,
                    c_buffers: 4,
                    p_buffers: bufs.as_mut_ptr(),
                };
                // SAFETY: self.ctx is valid and bufs[0] points inside self.enc_in for its exact length.
                let status = unsafe { DecryptMessage(&mut self.ctx, &mut desc, 0, ptr::null_mut()) };
                match status {
                    SEC_E_OK => {
                        let mut extra_len = 0usize;
                        let mut data_slice: Option<(usize, usize)> = None;
                        let base = self.enc_in.as_ptr() as usize;
                        for b in &bufs {
                            if b.buffer_type == SECBUFFER_DATA && b.cb_buffer > 0 && !b.pv_buffer.is_null() {
                                let off = (b.pv_buffer as usize).saturating_sub(base);
                                let len = b.cb_buffer as usize;
                                if off + len <= self.enc_in.len() {
                                    data_slice = Some((off, len));
                                }
                            } else if b.buffer_type == SECBUFFER_EXTRA && b.cb_buffer > 0 {
                                extra_len = b.cb_buffer as usize;
                            }
                        }
                        if let Some((off, len)) = data_slice {
                            self.dec_out.clear();
                            self.dec_pos = 0;
                            self.dec_out.extend_from_slice(&self.enc_in[off..off + len]);
                        }
                        if extra_len > 0 && extra_len <= self.enc_in.len() {
                            let drain_to = self.enc_in.len() - extra_len;
                            self.enc_in.drain(..drain_to);
                        } else {
                            self.enc_in.clear();
                        }
                    }
                    SEC_E_INCOMPLETE_MESSAGE => {
                        let mut tmp = [0u8; 16 * 1024];
                        let n = self.socket.read(&mut tmp)?;
                        if n == 0 {
                            self.eof = true;
                            return Ok(0);
                        }
                        self.enc_in.extend_from_slice(&tmp[..n]);
                    }
                    SEC_I_CONTEXT_EXPIRED => {
                        self.enc_in.clear();
                        self.eof = true;
                        return Ok(0);
                    }
                    SEC_I_RENEGOTIATE => {
                        let mut extra_len = 0usize;
                        for b in &bufs {
                            if b.buffer_type == SECBUFFER_EXTRA && b.cb_buffer > 0 {
                                extra_len = b.cb_buffer as usize;
                            }
                        }
                        if extra_len > 0 && extra_len <= self.enc_in.len() {
                            let drain_to = self.enc_in.len() - extra_len;
                            self.enc_in.drain(..drain_to);
                        } else {
                            self.enc_in.clear();
                        }
                        self.handshake(false)
                            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
                        self.query_sizes()
                            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
                    }
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::Other,
                            format!("Schannel DecryptMessage failed (0x{:08X})", status as u32),
                        ));
                    }
                }
            }
        }

        pub(super) fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let max_msg = (self.sizes.cb_maximum_message as usize).max(1);
            let hdr = self.sizes.cb_header as usize;
            let trl = self.sizes.cb_trailer as usize;
            let chunk = &buf[..buf.len().min(max_msg)];
            let mut wire = vec![0u8; hdr + chunk.len() + trl];
            wire[hdr..hdr + chunk.len()].copy_from_slice(chunk);
            let mut bufs = [
                SecBuffer {
                    cb_buffer: hdr as u32,
                    buffer_type: SECBUFFER_STREAM_HEADER,
                    pv_buffer: wire.as_mut_ptr().cast(),
                },
                SecBuffer {
                    cb_buffer: chunk.len() as u32,
                    buffer_type: SECBUFFER_DATA,
                    pv_buffer: unsafe { wire.as_mut_ptr().add(hdr).cast() },
                },
                SecBuffer {
                    cb_buffer: trl as u32,
                    buffer_type: SECBUFFER_STREAM_TRAILER,
                    pv_buffer: unsafe { wire.as_mut_ptr().add(hdr + chunk.len()).cast() },
                },
                SecBuffer::empty(),
            ];
            let mut desc = SecBufferDesc {
                ul_version: SECBUFFER_VERSION,
                c_buffers: 4,
                p_buffers: bufs.as_mut_ptr(),
            };
            // SAFETY: self.ctx is valid and bufs point into disjoint slices of wire.
            let status = unsafe { EncryptMessage(&mut self.ctx, 0, &mut desc, 0) };
            if status != SEC_E_OK {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("Schannel EncryptMessage failed (0x{:08X})", status as u32),
                ));
            }
            let total =
                bufs[0].cb_buffer as usize + bufs[1].cb_buffer as usize + bufs[2].cb_buffer as usize;
            self.socket.write_all(&wire[..total])?;
            Ok(chunk.len())
        }

        pub(super) fn flush(&mut self) -> io::Result<()> {
            self.socket.flush()
        }

        pub(super) fn shutdown(&mut self) {
            if self.has_ctx {
                let mut shut = SCHANNEL_SHUTDOWN;
                let mut in_buf = [SecBuffer {
                    cb_buffer: std::mem::size_of::<u32>() as u32,
                    buffer_type: SECBUFFER_TOKEN,
                    pv_buffer: (&mut shut as *mut u32).cast(),
                }];
                let mut in_desc = SecBufferDesc {
                    ul_version: SECBUFFER_VERSION,
                    c_buffers: 1,
                    p_buffers: in_buf.as_mut_ptr(),
                };
                // SAFETY: self.ctx is valid and in_desc points to a 4-byte SCHANNEL_SHUTDOWN token.
                unsafe {
                    if ApplyControlToken(&mut self.ctx, &mut in_desc) == SEC_E_OK {
                        let mut out_buf = [SecBuffer {
                            cb_buffer: 0,
                            buffer_type: SECBUFFER_TOKEN,
                            pv_buffer: ptr::null_mut(),
                        }];
                        let mut out_desc = SecBufferDesc {
                            ul_version: SECBUFFER_VERSION,
                            c_buffers: 1,
                            p_buffers: out_buf.as_mut_ptr(),
                        };
                        let mut attrs = 0u32;
                        let mut expiry = 0i64;
                        let _ = InitializeSecurityContextW(
                            &mut self.cred,
                            &mut self.ctx,
                            self.target_wide.as_ptr(),
                            ISC_REQ_SEQUENCE_DETECT
                                | ISC_REQ_REPLAY_DETECT
                                | ISC_REQ_CONFIDENTIALITY
                                | ISC_REQ_ALLOC_MEMORY
                                | ISC_REQ_STREAM,
                            0,
                            SECURITY_NATIVE_DREP,
                            ptr::null_mut(),
                            0,
                            &mut self.ctx,
                            &mut out_desc,
                            &mut attrs,
                            &mut expiry,
                        );
                        if !out_buf[0].pv_buffer.is_null() {
                            if out_buf[0].cb_buffer > 0 {
                                let slice = std::slice::from_raw_parts(
                                    out_buf[0].pv_buffer.cast::<u8>(),
                                    out_buf[0].cb_buffer as usize,
                                );
                                let _ = self.socket.write_all(slice);
                            }
                            FreeContextBuffer(out_buf[0].pv_buffer);
                        }
                    }
                }
            }
            let _ = self.socket.shutdown(Shutdown::Write);
        }
    }

    impl Drop for SchannelStream {
        fn drop(&mut self) {
            unsafe {
                if self.has_ctx {
                    DeleteSecurityContext(&mut self.ctx);
                    self.has_ctx = false;
                }
                FreeCredentialsHandle(&mut self.cred);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn schannel_abi_layouts_match_win64_sdk() {
            assert_eq!(std::mem::size_of::<SecPkgContextStreamSizes>(), 20);
            #[cfg(target_pointer_width = "64")]
            {
                assert_eq!(std::mem::size_of::<SecHandle>(), 16);
                assert_eq!(std::mem::size_of::<SecBuffer>(), 16);
                assert_eq!(std::mem::size_of::<SecBufferDesc>(), 16);
                assert_eq!(std::mem::size_of::<SchannelCred>(), 80);
            }
        }
    }
}

#[cfg(windows)]
mod winhttp {
    use super::{Reply, Request};
    use std::{
        ffi::c_void,
        ptr,
        sync::{
            atomic::{AtomicBool, Ordering},
            Mutex,
        },
        time::Duration,
    };

    type Handle = *mut c_void;

    const ACCESS_TYPE_NO_PROXY: u32 = 1;
    const FLAG_SECURE: u32 = 0x0080_0000;
    const OPTION_DISABLE_FEATURE: u32 = 63;
    const DISABLE_COOKIES: u32 = 0x0000_0001;
    const DISABLE_REDIRECTS: u32 = 0x0000_0002;
    const QUERY_STATUS_CODE: u32 = 19;
    const QUERY_RAW_HEADERS_CRLF: u32 = 22;
    const QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
    const READ_BLOCK: usize = 16 * 1024;

    #[link(name = "winhttp")]
    extern "system" {
        fn WinHttpOpen(
            agent: *const u16,
            access: u32,
            proxy: *const u16,
            reserved: *const u16,
            flags: u32,
        ) -> Handle;
        fn WinHttpConnect(session: Handle, host: *const u16, port: u16, reserved: u32) -> Handle;
        fn WinHttpOpenRequest(
            connect: Handle,
            verb: *const u16,
            path: *const u16,
            reserved: *const u16,
            reference: *const u16,
            headers: *const *const u16,
            flags: u32,
        ) -> Handle;
        fn WinHttpSetTimeouts(
            handle: Handle,
            resolve: i32,
            connect: i32,
            send: i32,
            receive: i32,
        ) -> i32;
        fn WinHttpSetOption(handle: Handle, option: u32, buffer: *mut c_void, size: u32) -> i32;
        fn WinHttpSendRequest(
            request: Handle,
            headers: *const u16,
            header_length: u32,
            body: *mut c_void,
            body_length: u32,
            total_length: u32,
            context: usize,
        ) -> i32;
        fn WinHttpReceiveResponse(request: Handle, reserved: *mut c_void) -> i32;
        fn WinHttpQueryDataAvailable(request: Handle, available: *mut u32) -> i32;
        fn WinHttpQueryHeaders(
            request: Handle,
            level: u32,
            name: *const u16,
            buffer: *mut c_void,
            size: *mut u32,
            index: *mut u32,
        ) -> i32;
        fn WinHttpReadData(request: Handle, buffer: *mut c_void, size: u32, read: *mut u32) -> i32;
        fn WinHttpCloseHandle(handle: Handle) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLastError() -> u32;
    }

    /// A handle closed when the request finishes, on every path.
    struct Owned(Handle);

    impl Drop for Owned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: the handle came from WinHttpOpen, WinHttpConnect or
                // WinHttpOpenRequest and is closed nowhere else.
                unsafe { WinHttpCloseHandle(self.0) };
            }
        }
    }

    /// A text encoded for the operating system string arguments.
    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Milliseconds for a timeout argument, clamped to the signed range.
    fn millis(timeout: Duration) -> i32 {
        timeout.as_millis().min(i32::MAX as u128) as i32
    }

    /// The reason the operating system gave for a failed call.
    fn failed(step: &str) -> String {
        // SAFETY: the last operating system call failed and its code is still
        // held by this thread.
        format!("{step} failed (error {})", unsafe { GetLastError() })
    }

    pub(super) fn send_cancellable(
        request: &Request<'_>,
        cancel: &AtomicBool,
    ) -> Result<Reply, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let agent = wide("Disc Library");
        // SAFETY: the agent argument is a NUL-terminated wide string, the
        // proxy and user agent arguments are null, and the access type and
        // flags are constants.
        let session = unsafe {
            WinHttpOpen(
                agent.as_ptr(),
                ACCESS_TYPE_NO_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            )
        };
        if session.is_null() {
            return Err(failed("The encrypted transport did not start"));
        }
        let session = Owned(session);
        // SAFETY: the session handle is live and every timeout is positive.
        if unsafe {
            WinHttpSetTimeouts(
                session.0,
                millis(request.timeout),
                millis(request.connect_timeout),
                millis(request.timeout),
                millis(request.timeout),
            )
        } == 0
        {
            return Err(failed("The encrypted transport could not be timed"));
        }
        let host = wide(request.host);
        // SAFETY: the session handle is live, the host is a NUL-terminated
        // wide string, and the port and reserved arguments are constants.
        let connect = unsafe { WinHttpConnect(session.0, host.as_ptr(), request.port, 0) };
        if connect.is_null() {
            return Err(failed("The peer could not be connected"));
        }
        let connect = Owned(connect);
        let verb = wide(request.verb);
        let path = wide(request.path);
        // SAFETY: the connect handle is live, the verb and target are
        // NUL-terminated wide strings, the remaining arguments are null, and
        // the flag marks the connection as encrypted.
        let opened = unsafe {
            WinHttpOpenRequest(
                connect.0,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                FLAG_SECURE,
            )
        };
        if opened.is_null() {
            return Err(failed("The encrypted request could not be opened"));
        }
        // Hold the raw handle in a mutex so either the cancel watcher (to abort
        // a blocking synchronous WinHTTP call) or the cleanup step closes it at
        // most once.
        let shared_handle = Mutex::new(opened as usize);
        let done = AtomicBool::new(false);
        let result = std::thread::scope(|scope| {
            let shared_ref = &shared_handle;
            let done_ref = &done;
            scope.spawn(move || {
                while !done_ref.load(Ordering::Acquire) {
                    if cancel.load(Ordering::Relaxed) {
                        let raw = {
                            let mut guard = shared_ref
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            std::mem::replace(&mut *guard, 0)
                        };
                        if raw != 0 {
                            // SAFETY: `raw` was taken exclusively from
                            // `shared_ref`, so `WinHttpCloseHandle` is called
                            // at most once and aborts any blocking WinHTTP I/O.
                            unsafe { WinHttpCloseHandle(raw as Handle) };
                        }
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            });
            let outcome = execute_request(opened, request, cancel);
            done.store(true, Ordering::Release);
            outcome
        });
        let remaining = {
            let mut guard = shared_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, 0)
        };
        if remaining != 0 {
            // SAFETY: `remaining` was not closed by the cancel watcher.
            unsafe { WinHttpCloseHandle(remaining as Handle) };
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        result
    }

    fn execute_request(
        request_handle: Handle,
        request: &Request<'_>,
        cancel: &AtomicBool,
    ) -> Result<Reply, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        let mut disabled = DISABLE_COOKIES | DISABLE_REDIRECTS;
        // SAFETY: WINHTTP_OPTION_DISABLE_FEATURE applies to request handles;
        // the buffer holds one flag word of the size it reports.
        if unsafe {
            WinHttpSetOption(
                request_handle,
                OPTION_DISABLE_FEATURE,
                &mut disabled as *mut u32 as *mut c_void,
                std::mem::size_of::<u32>() as u32,
            )
        } == 0
        {
            return Err(failed("The encrypted transport could not be restricted"));
        }

        let mut headers: Vec<u16> = Vec::new();
        for (name, value) in request.headers {
            headers.extend(format!("{name}: {value}\r\n").encode_utf16());
        }
        let header_len = headers.len() as u32;
        if !headers.is_empty() {
            headers.push(0);
        }
        let header_text = if headers.is_empty() {
            ptr::null()
        } else {
            headers.as_ptr()
        };
        let body_text = if request.body.is_empty() {
            ptr::null_mut()
        } else {
            request.body.as_ptr().cast_mut().cast()
        };
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        // SAFETY: the request handle is live, the header buffer is a
        // NUL-terminated wide string or null with a zero length, the body
        // buffer is valid for the body length or null, and the context is
        // unused.
        if unsafe {
            WinHttpSendRequest(
                request_handle,
                header_text,
                header_len,
                body_text,
                request.body.len() as u32,
                request.body.len() as u32,
                0,
            )
        } == 0
        {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            return Err(failed("The encrypted request could not be sent"));
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        // SAFETY: the request handle is live and the reserved argument is null.
        if unsafe { WinHttpReceiveResponse(request_handle, ptr::null_mut()) } == 0 {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            return Err(failed("The peer did not answer"));
        }

        let mut code = 0u32;
        let mut size = std::mem::size_of::<u32>() as u32;
        // SAFETY: the request handle is live, the name argument is null, and
        // the buffer holds one number whose size is reported back.
        if unsafe {
            WinHttpQueryHeaders(
                request_handle,
                QUERY_STATUS_CODE | QUERY_FLAG_NUMBER,
                ptr::null(),
                &mut code as *mut u32 as *mut c_void,
                &mut size,
                ptr::null_mut(),
            )
        } == 0
        {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            return Err(failed("The peer answer carried no status"));
        }

        let mut resp_headers: Vec<(String, String)> = Vec::new();
        let mut raw_hdr_bytes = 0u32;
        // SAFETY: size probe for WINHTTP_QUERY_RAW_HEADERS_CRLF.
        unsafe {
            let _ = WinHttpQueryHeaders(
                request_handle,
                QUERY_RAW_HEADERS_CRLF,
                ptr::null(),
                ptr::null_mut(),
                &mut raw_hdr_bytes,
                ptr::null_mut(),
            );
        }
        if raw_hdr_bytes > 0 && raw_hdr_bytes <= 64 * 1024 {
            let mut wide_buf = vec![0u16; (raw_hdr_bytes as usize + 1) / 2];
            // SAFETY: `wide_buf` holds at least `raw_hdr_bytes` bytes.
            if unsafe {
                WinHttpQueryHeaders(
                    request_handle,
                    QUERY_RAW_HEADERS_CRLF,
                    ptr::null(),
                    wide_buf.as_mut_ptr().cast(),
                    &mut raw_hdr_bytes,
                    ptr::null_mut(),
                )
            } != 0
            {
                let units = (raw_hdr_bytes as usize / 2).min(wide_buf.len());
                let text = String::from_utf16_lossy(&wide_buf[..units]);
                for line in text.split("\r\n").skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim();
                        if !key.is_empty() {
                            resp_headers.push((key.to_owned(), v.trim().to_owned()));
                        }
                    }
                }
            }
        }

        let mut body = Vec::new();
        let mut block = [0u8; READ_BLOCK];
        while body.len() < request.max_reply {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let mut available = 0u32;
            // SAFETY: the request handle is live and the buffer holds one count.
            if unsafe { WinHttpQueryDataAvailable(request_handle, &mut available) } == 0 {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                return Err(failed("The peer answer could not be read"));
            }
            if available == 0 {
                break;
            }
            let count = (available as usize)
                .min(READ_BLOCK)
                .min(request.max_reply - body.len());
            let mut read = 0u32;
            // SAFETY: the request handle is live, the buffer holds the
            // requested count and the count argument names that size.
            if unsafe {
                WinHttpReadData(
                    request_handle,
                    block.as_mut_ptr().cast(),
                    count as u32,
                    &mut read,
                )
            } == 0
            {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                return Err(failed("The peer answer could not be read"));
            }
            if read == 0 {
                break;
            }
            body.extend_from_slice(&block[..read as usize]);
        }
        Ok(Reply {
            code: u16::try_from(code).unwrap_or(0),
            headers: resp_headers,
            body,
        })
    }
}

#[cfg(target_os = "linux")]
mod system_tls {
    use super::{Reply, Request};
    use std::{
        ffi::{c_void, CString},
        io::ErrorKind,
        net::{TcpStream, ToSocketAddrs},
        os::unix::io::AsRawFd,
        ptr,
        sync::atomic::{AtomicBool, Ordering},
        time::Instant,
    };

    const SSL_VERIFY_PEER: i32 = 0x01;
    const X509_V_OK: isize = 0;
    const SSL_CTRL_SET_TLSEXT_HOSTNAME: i32 = 55;
    const TLSEXT_NAMETYPE_HOST_NAME: i32 = 0;
    const SSL_CTRL_SET_MIN_PROTO_VERSION: i32 = 123;
    const SSL_CTRL_SET_MAX_PROTO_VERSION: i32 = 124;
    const TLS_VERSION_1_2: i32 = 0x0303;
    const TLS_VERSION_1_3: i32 = 0x0304;
    const SSL_ERROR_WANT_READ: i32 = 2;
    const SSL_ERROR_WANT_WRITE: i32 = 3;
    const SSL_ERROR_ZERO_RETURN: i32 = 6;
    const POLLIN: i16 = 0x0001;
    const POLLOUT: i16 = 0x0004;
    const HEAD_LIMIT: usize = 64 * 1024;
    const READ_BLOCK: usize = 16 * 1024;

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    }

    fn wait_ready(
        fd: i32,
        events: i16,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err("The peer did not answer in time".into());
            }
            let slice_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .min(50) as i32;
            let mut pfd = PollFd {
                fd,
                events,
                revents: 0,
            };
            // SAFETY: `pfd` points to one valid `PollFd` entry and `nfds` is 1.
            let rc = unsafe { poll(&mut pfd, 1, slice_ms.max(1)) };
            if rc > 0 {
                return Ok(());
            }
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err("The encrypted connection closed".into());
            }
        }
    }

    #[link(name = "ssl")]
    #[link(name = "crypto")]
    extern "C" {
        fn TLS_client_method() -> *const c_void;
        fn SSL_CTX_new(method: *const c_void) -> *mut c_void;
        fn SSL_CTX_ctrl(
            context: *mut c_void,
            command: i32,
            value: isize,
            argument: *mut c_void,
        ) -> isize;
        fn SSL_CTX_set_default_verify_paths(context: *mut c_void) -> i32;
        fn SSL_CTX_set_verify(context: *mut c_void, mode: i32, callback: *mut c_void) -> i32;
        fn SSL_CTX_free(context: *mut c_void);
        fn SSL_new(context: *mut c_void) -> *mut c_void;
        fn SSL_set_fd(ssl: *mut c_void, descriptor: i32) -> i32;
        fn SSL_set1_host(ssl: *mut c_void, hostname: *const std::ffi::c_char) -> i32;
        fn SSL_ctrl(ssl: *mut c_void, command: i32, value: isize, argument: *mut c_void) -> isize;
        fn SSL_connect(ssl: *mut c_void) -> i32;
        fn SSL_read(ssl: *mut c_void, buffer: *mut u8, count: i32) -> i32;
        fn SSL_write(ssl: *mut c_void, buffer: *const u8, count: i32) -> i32;
        fn SSL_get_error(ssl: *mut c_void, code: i32) -> i32;
        fn SSL_get_verify_result(ssl: *mut c_void) -> isize;
        fn SSL_shutdown(ssl: *mut c_void) -> i32;
        fn SSL_free(ssl: *mut c_void);
    }

    /// How the body of an answer is framed.
    enum Framing {
        Length(usize),
        Chunked,
        UntilEnd,
    }

    /// An encrypted connection to one peer.
    ///
    /// The caller keeps the socket alive for the life of the connection: the
    /// TLS library borrows the descriptor and does not close it.
    struct Connection {
        context: *mut c_void,
        ssl: *mut c_void,
    }

    impl Connection {
        fn open_cancellable(
            socket: &TcpStream,
            host_name: &str,
            deadline: Instant,
            cancel: &AtomicBool,
        ) -> Result<Connection, String> {
            let clean_host = host_name.trim_start_matches('[').trim_end_matches(']');
            let host = CString::new(clean_host).map_err(|_| "The endpoint host is not valid")?;
            // SAFETY: the method table is a static table owned by the TLS library.
            let method = unsafe { TLS_client_method() };
            // SAFETY: the method table outlives the context built from it.
            let context = unsafe { SSL_CTX_new(method) };
            if context.is_null() {
                return Err("The encrypted transport did not start".into());
            }
            // SAFETY: the context is live, the control numbers and the values
            // they take are constants, and the callback argument is null.
            unsafe {
                SSL_CTX_ctrl(
                    context,
                    SSL_CTRL_SET_MIN_PROTO_VERSION,
                    TLS_VERSION_1_2 as isize,
                    ptr::null_mut(),
                );
                SSL_CTX_ctrl(
                    context,
                    SSL_CTRL_SET_MAX_PROTO_VERSION,
                    TLS_VERSION_1_3 as isize,
                    ptr::null_mut(),
                );
                SSL_CTX_set_default_verify_paths(context);
                SSL_CTX_set_verify(context, SSL_VERIFY_PEER, ptr::null_mut());
            }
            // SAFETY: the context is live.
            let ssl = unsafe { SSL_new(context) };
            if ssl.is_null() {
                // SAFETY: the context is live and is used nowhere else.
                unsafe { SSL_CTX_free(context) };
                return Err("The encrypted transport did not start".into());
            }
            let fd = socket.as_raw_fd();
            // SAFETY: the descriptor belongs to the socket, which outlives
            // this connection, and the TLS library does not close it.
            if unsafe { SSL_set_fd(ssl, fd) } != 1 {
                // SAFETY: both handles are live.
                unsafe {
                    SSL_free(ssl);
                    SSL_CTX_free(context);
                }
                return Err("The encrypted connection could not be prepared".into());
            }
            // SAFETY: the connection is live and the host is a NUL-terminated
            // C string; enforce both SNI and certificate hostname matching.
            unsafe {
                SSL_ctrl(
                    ssl,
                    SSL_CTRL_SET_TLSEXT_HOSTNAME,
                    TLSEXT_NAMETYPE_HOST_NAME as isize,
                    host.as_ptr().cast_mut().cast(),
                );
                let _ = SSL_set1_host(ssl, host.as_ptr());
            }
            loop {
                if cancel.load(Ordering::Relaxed) {
                    unsafe {
                        SSL_free(ssl);
                        SSL_CTX_free(context);
                    }
                    return Err("Cancelled".into());
                }
                // SAFETY: the connection is bound to a live non-blocking descriptor.
                let established = unsafe { SSL_connect(ssl) };
                if established == 1 {
                    return Ok(Connection { context, ssl });
                }
                // SAFETY: the connection is live and the code came from SSL_connect above.
                let code = unsafe { SSL_get_error(ssl, established) };
                let wait = match code {
                    SSL_ERROR_WANT_READ => wait_ready(fd, POLLIN, deadline, cancel),
                    SSL_ERROR_WANT_WRITE => wait_ready(fd, POLLOUT, deadline, cancel),
                    _ => {
                        let reason = if unsafe { SSL_get_verify_result(ssl) } != X509_V_OK {
                            "The peer certificate is not trusted".to_owned()
                        } else {
                            stall()
                        };
                        unsafe {
                            SSL_free(ssl);
                            SSL_CTX_free(context);
                        }
                        return Err(reason);
                    }
                };
                if let Err(reason) = wait {
                    unsafe {
                        SSL_free(ssl);
                        SSL_CTX_free(context);
                    }
                    return Err(reason);
                }
            }
        }

        fn open_host(socket: &TcpStream, host_name: &str) -> Result<Connection, String> {
            let clean_host = host_name.trim_start_matches('[').trim_end_matches(']');
            let host = CString::new(clean_host).map_err(|_| "The endpoint host is not valid")?;
            // SAFETY: the method table is a static table owned by the TLS library.
            let method = unsafe { TLS_client_method() };
            // SAFETY: the method table outlives the context built from it.
            let context = unsafe { SSL_CTX_new(method) };
            if context.is_null() {
                return Err("The encrypted transport did not start".into());
            }
            // SAFETY: the context is live, the control numbers and the values
            // they take are constants, and the callback argument is null.
            unsafe {
                SSL_CTX_ctrl(
                    context,
                    SSL_CTRL_SET_MIN_PROTO_VERSION,
                    TLS_VERSION_1_2 as isize,
                    ptr::null_mut(),
                );
                SSL_CTX_ctrl(
                    context,
                    SSL_CTRL_SET_MAX_PROTO_VERSION,
                    TLS_VERSION_1_3 as isize,
                    ptr::null_mut(),
                );
                SSL_CTX_set_default_verify_paths(context);
                SSL_CTX_set_verify(context, SSL_VERIFY_PEER, ptr::null_mut());
            }
            // SAFETY: the context is live.
            let ssl = unsafe { SSL_new(context) };
            if ssl.is_null() {
                // SAFETY: the context is live and is used nowhere else.
                unsafe { SSL_CTX_free(context) };
                return Err("The encrypted transport did not start".into());
            }
            // SAFETY: the descriptor belongs to the socket, which outlives
            // this connection, and the TLS library does not close it.
            if unsafe { SSL_set_fd(ssl, socket.as_raw_fd()) } != 1 {
                // SAFETY: both handles are live.
                unsafe {
                    SSL_free(ssl);
                    SSL_CTX_free(context);
                }
                return Err("The encrypted connection could not be prepared".into());
            }
            // SAFETY: the connection is live and the host is a NUL-terminated
            // C string; enforce both SNI and certificate hostname matching.
            unsafe {
                SSL_ctrl(
                    ssl,
                    SSL_CTRL_SET_TLSEXT_HOSTNAME,
                    TLSEXT_NAMETYPE_HOST_NAME as isize,
                    host.as_ptr().cast_mut().cast(),
                );
                let _ = SSL_set1_host(ssl, host.as_ptr());
            }
            // SAFETY: the connection is bound to a live descriptor.
            let established = unsafe { SSL_connect(ssl) };
            if established != 1 {
                // SAFETY: the connection is live and the verify result and
                // the operating system error belong to the call above.
                let reason = if unsafe { SSL_get_verify_result(ssl) } != X509_V_OK {
                    "The peer certificate is not trusted".to_owned()
                } else {
                    stall()
                };
                // SAFETY: both handles are live.
                unsafe {
                    SSL_free(ssl);
                    SSL_CTX_free(context);
                }
                return Err(reason);
            }
            Ok(Connection { context, ssl })
        }

        fn write(&self, bytes: &[u8]) -> Result<(), String> {
            let mut sent = 0usize;
            while sent < bytes.len() {
                let count = (bytes.len() - sent).min(i32::MAX as usize) as i32;
                // SAFETY: the connection is live and the buffer is valid for
                // the whole count.
                let written = unsafe { SSL_write(self.ssl, bytes[sent..].as_ptr(), count) };
                if written <= 0 {
                    return Err(stalled(self.ssl, written));
                }
                sent += written as usize;
            }
            Ok(())
        }

        fn read(&self, buffer: &mut [u8]) -> Result<usize, String> {
            // SAFETY: the connection is live and the buffer is valid for the
            // whole count.
            let count = unsafe { SSL_read(self.ssl, buffer.as_mut_ptr(), buffer.len() as i32) };
            if count > 0 {
                return Ok(count as usize);
            }
            // SAFETY: the connection is live and the code came from the call above.
            if unsafe { SSL_get_error(self.ssl, count) } == SSL_ERROR_ZERO_RETURN {
                return Ok(0);
            }
            Err(stalled(self.ssl, count))
        }

        fn write_cancellable(
            &self,
            fd: i32,
            bytes: &[u8],
            deadline: Instant,
            cancel: &AtomicBool,
        ) -> Result<(), String> {
            let mut sent = 0usize;
            while sent < bytes.len() {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                let count = (bytes.len() - sent).min(i32::MAX as usize) as i32;
                // SAFETY: the connection is live and the buffer is valid for
                // the whole count.
                let written = unsafe { SSL_write(self.ssl, bytes[sent..].as_ptr(), count) };
                if written > 0 {
                    sent += written as usize;
                    continue;
                }
                // SAFETY: the connection is live and the code came from SSL_write above.
                match unsafe { SSL_get_error(self.ssl, written) } {
                    SSL_ERROR_WANT_READ => wait_ready(fd, POLLIN, deadline, cancel)?,
                    SSL_ERROR_WANT_WRITE => wait_ready(fd, POLLOUT, deadline, cancel)?,
                    _ => return Err(stalled(self.ssl, written)),
                }
            }
            Ok(())
        }

        fn read_cancellable(
            &self,
            fd: i32,
            buffer: &mut [u8],
            deadline: Instant,
            cancel: &AtomicBool,
        ) -> Result<usize, String> {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                // SAFETY: the connection is live and the buffer is valid for
                // the whole count.
                let count =
                    unsafe { SSL_read(self.ssl, buffer.as_mut_ptr(), buffer.len() as i32) };
                if count > 0 {
                    return Ok(count as usize);
                }
                // SAFETY: the connection is live and the code came from SSL_read above.
                match unsafe { SSL_get_error(self.ssl, count) } {
                    SSL_ERROR_ZERO_RETURN => return Ok(0),
                    SSL_ERROR_WANT_READ => wait_ready(fd, POLLIN, deadline, cancel)?,
                    SSL_ERROR_WANT_WRITE => wait_ready(fd, POLLOUT, deadline, cancel)?,
                    _ => return Err(stalled(self.ssl, count)),
                }
            }
        }

        /// Read one complete answer, bounded by the caller's size limit and
        /// aborting promptly when `cancel` becomes true.
        fn answer_cancellable(
            &self,
            fd: i32,
            limit: usize,
            deadline: Instant,
            cancel: &AtomicBool,
        ) -> Result<Reply, String> {
            let mut raw = Vec::new();
            let head_end = loop {
                if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break end + 4;
                }
                if raw.len() >= HEAD_LIMIT {
                    return Err("The peer sent an incomplete answer".into());
                }
                let mut block = [0u8; READ_BLOCK];
                let count = self.read_cancellable(fd, &mut block, deadline, cancel)?;
                if count == 0 {
                    return Err("The peer sent an incomplete answer".into());
                }
                raw.extend_from_slice(&block[..count]);
            };
            let head = &raw[..head_end];
            let code = status_code(head).ok_or("The peer sent an incomplete answer")?;
            let body = if code == 204 || code == 304 {
                Vec::new()
            } else {
                match framing(head) {
                    Framing::Length(length) => {
                        while raw.len() < head_end + length {
                            if self.read_block_cancellable(fd, &mut raw, limit, deadline, cancel)?
                                == 0
                            {
                                break;
                            }
                        }
                        raw[head_end..].to_vec()
                    }
                    Framing::Chunked => {
                        while !chunked_complete(&raw, head_end) {
                            if self.read_block_cancellable(fd, &mut raw, limit, deadline, cancel)?
                                == 0
                            {
                                break;
                            }
                        }
                        dechunk(&raw, head_end).ok_or("The peer sent an incomplete answer")?
                    }
                    Framing::UntilEnd => {
                        while self.read_block_cancellable(fd, &mut raw, limit, deadline, cancel)?
                            > 0
                        {}
                        raw[head_end..].to_vec()
                    }
                }
            };
            let mut resp_headers = Vec::new();
            if let Ok(head_text) = std::str::from_utf8(&raw[..head_end]) {
                for line in head_text.split("\r\n").skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim();
                        if !key.is_empty() {
                            resp_headers.push((key.to_owned(), v.trim().to_owned()));
                        }
                    }
                }
            }
            Ok(Reply {
                code,
                headers: resp_headers,
                body,
            })
        }

        /// Read one block of answer data, stopping at the size limit.
        fn read_block_cancellable(
            &self,
            fd: i32,
            raw: &mut Vec<u8>,
            limit: usize,
            deadline: Instant,
            cancel: &AtomicBool,
        ) -> Result<usize, String> {
            if raw.len() >= limit {
                return Ok(0);
            }
            let mut block = [0u8; READ_BLOCK];
            let count = self
                .read_cancellable(fd, &mut block, deadline, cancel)?
                .min(limit - raw.len());
            raw.extend_from_slice(&block[..count]);
            Ok(count)
        }
    }

    impl Drop for Connection {
        fn drop(&mut self) {
            // SAFETY: both handles are live; the shutdown closes the peer
            // direction and the free releases both objects. The caller keeps
            // the descriptor, which the TLS library does not own.
            unsafe {
                SSL_shutdown(self.ssl);
                SSL_free(self.ssl);
                SSL_CTX_free(self.context);
            }
        }
    }

    pub(super) struct LinuxTlsStream {
        // Declared first so Connection drops (SSL_shutdown/SSL_free) BEFORE TcpStream closes its fd.
        conn: Option<Connection>,
        socket: TcpStream,
    }

    // SAFETY: LinuxTlsStream owns its SSL_CTX, SSL, and TcpStream exclusively and
    // never shares raw OpenSSL handles across threads concurrently.
    unsafe impl Send for LinuxTlsStream {}

    impl LinuxTlsStream {
        pub(super) fn connect(
            host: &str,
            port: u16,
            timeout: std::time::Duration,
            low_latency: bool,
        ) -> Result<Self, String> {
            let clean_host = host.trim_start_matches('[').trim_end_matches(']');
            let addrs: Vec<_> = (clean_host, port)
                .to_socket_addrs()
                .map_err(|e| format!("Could not resolve {host}:{port}: {e}"))?
                .collect();
            if addrs.is_empty() {
                return Err(format!(
                    "The TLS endpoint {host}:{port} resolved to nothing"
                ));
            }
            let deadline = std::time::Instant::now() + timeout;
            let mut last_err = None;
            let mut connected = None;
            for (idx, addr) in addrs.iter().enumerate() {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let left = (addrs.len() - idx) as u32;
                let attempt_timeout = (remaining / left)
                    .max(std::time::Duration::from_millis(250))
                    .min(remaining);
                match TcpStream::connect_timeout(addr, attempt_timeout) {
                    Ok(s) => {
                        connected = Some(s);
                        break;
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            let socket = connected.ok_or_else(|| {
                let msg = last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "timed out".to_owned());
                format!("Could not reach {host}:{port}: {msg}")
            })?;
            let _ = socket.set_nodelay(low_latency);
            socket
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("Could not set TLS read timeout: {e}"))?;
            socket
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("Could not set TLS write timeout: {e}"))?;
            let conn = Connection::open_host(&socket, clean_host)?;
            Ok(Self {
                conn: Some(conn),
                socket,
            })
        }

        pub(super) fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let Some(ref conn) = self.conn else {
                return Ok(0);
            };
            conn.read(buf)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
        }

        pub(super) fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let Some(ref conn) = self.conn else {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "TLS connection is closed",
                ));
            };
            conn.write(buf)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            Ok(buf.len())
        }

        pub(super) fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }

        pub(super) fn shutdown(&mut self) {
            self.conn.take();
            let _ = self.socket.shutdown(std::net::Shutdown::Write);
        }
    }

    pub(super) fn send_cancellable(
        request: &Request<'_>,
        cancel: &AtomicBool,
    ) -> Result<Reply, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let addrs: Vec<_> = (request.host, request.port)
            .to_socket_addrs()
            .map_err(|e| format!("Cannot reach the endpoint: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err("The endpoint has no address".into());
        }
        let connect_deadline = Instant::now() + request.connect_timeout;
        let mut last_err = None;
        let mut connected = None;
        for (idx, addr) in addrs.iter().enumerate() {
            let remaining = connect_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let left = (addrs.len() - idx) as u32;
            let attempt_timeout = (remaining / left)
                .max(std::time::Duration::from_millis(250))
                .min(remaining);
            match TcpStream::connect_timeout(addr, attempt_timeout) {
                Ok(s) => {
                    connected = Some(s);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let socket = connected.ok_or_else(|| {
            let msg = last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "timed out".to_owned());
            format!("Cannot reach the endpoint: {msg}")
        })?;
        socket.set_nonblocking(true).map_err(|e| e.to_string())?;
        let fd = socket.as_raw_fd();
        let deadline = Instant::now() + request.timeout;
        let connection = Connection::open_cancellable(&socket, request.host, deadline, cancel)?;
        let mut wire = head(request);
        if !request.body.is_empty() {
            wire.extend_from_slice(request.body);
        }
        connection.write_cancellable(fd, &wire, deadline, cancel)?;
        let reply = connection.answer_cancellable(fd, request.max_reply, deadline, cancel)?;
        drop(connection);
        drop(socket);
        Ok(reply)
    }

    /// The request head sent over the encrypted connection.
    fn head(request: &Request<'_>) -> Vec<u8> {
        let mut head = format!(
            "{} {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nAccept: application/json\r\nContent-Length: {}\r\n",
            request.verb,
            request.path,
            request.host,
            request.port,
            request.body.len()
        );
        for (name, value) in request.headers {
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        head.into_bytes()
    }

    /// The status code of an answer head.
    fn status_code(head: &[u8]) -> Option<u16> {
        let end = head.iter().position(|b| *b == b'\r')?;
        std::str::from_utf8(&head[..end])
            .ok()?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()
    }

    /// How the body of an answer is framed.
    fn framing(head: &[u8]) -> Framing {
        for line in head.split(|b| *b == b'\n').skip(1) {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            let Some(split) = line.iter().position(|b| *b == b':') else {
                continue;
            };
            let (name, value) = (&line[..split], &line[split + 1..]);
            if name.eq_ignore_ascii_case(b"content-length") {
                let length = std::str::from_utf8(value)
                    .map(|text| text.trim().parse::<usize>().ok())
                    .unwrap_or(None);
                if let Some(length) = length {
                    return Framing::Length(length);
                }
            }
            if name.eq_ignore_ascii_case(b"transfer-encoding")
                && value
                    .windows(7)
                    .any(|window| window.eq_ignore_ascii_case(b"chunked"))
            {
                return Framing::Chunked;
            }
        }
        Framing::UntilEnd
    }

    /// True when a chunked body has been read to its final chunk.
    fn chunked_complete(raw: &[u8], start: usize) -> bool {
        let mut position = start;
        loop {
            let Some(end) = raw[position..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .map(|index| position + index)
            else {
                return false;
            };
            let Some(size) = chunk_size(&raw[position..end]) else {
                return false;
            };
            position = end + 2;
            if size == 0 {
                return true;
            }
            if raw.len() < position + size + 2 {
                return false;
            }
            position += size + 2;
        }
    }

    /// The body of a chunked answer.
    fn dechunk(raw: &[u8], start: usize) -> Option<Vec<u8>> {
        let mut body = Vec::new();
        let mut position = start;
        loop {
            let end = raw[position..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .map(|index| position + index)?;
            let Some(size) = chunk_size(&raw[position..end]) else {
                return None;
            };
            position = end + 2;
            if size == 0 {
                return Some(body);
            }
            if raw.len() < position + size + 2 {
                return None;
            }
            body.extend_from_slice(&raw[position..position + size]);
            position += size + 2;
        }
    }

    /// The length named by one chunk header, extension ignored.
    fn chunk_size(line: &[u8]) -> Option<usize> {
        std::str::from_utf8(line)
            .ok()?
            .split(';')
            .next()?
            .trim()
            .parse()
            .ok()
    }

    /// The reason a call stopped before the handshake completed.
    fn stall() -> String {
        match std::io::Error::last_os_error().kind() {
            ErrorKind::TimedOut => "The peer did not answer in time".to_owned(),
            _ => "The encrypted connection could not be established".to_owned(),
        }
    }

    /// The reason a read or a write stopped before it completed.
    fn stalled(ssl: *mut c_void, code: i32) -> String {
        // SAFETY: the connection is live and the code came from the call that
        // stopped, and the operating system error belongs to it.
        match unsafe { SSL_get_error(ssl, code) } {
            SSL_ERROR_ZERO_RETURN => "The peer closed the encrypted connection".into(),
            _ => match std::io::Error::last_os_error().kind() {
                ErrorKind::TimedOut => "The peer did not answer in time".to_owned(),
                _ => "The encrypted connection closed".to_owned(),
            },
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::send;
        use super::*;
        use std::{
            ffi::{c_void, CString},
            fs,
            net::{TcpListener, TcpStream},
            os::unix::io::AsRawFd,
            path::{Path, PathBuf},
            thread,
            time::{Duration, SystemTime, UNIX_EPOCH},
        };

        #[link(name = "ssl")]
        extern "C" {
            fn TLS_server_method() -> *const c_void;
            fn SSL_CTX_use_certificate_chain_file(context: *mut c_void, file: *const i8) -> i32;
            fn SSL_CTX_use_PrivateKey_file(context: *mut c_void, file: *const i8, kind: i32)
                -> i32;
            fn SSL_accept(ssl: *mut c_void) -> i32;
        }

        const PEM_FILE: i32 = 1;
        static SSL_CERT_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

        /// A certificate for the test peer, trusted through SSL_CERT_FILE.
        const CERTIFICATE: &str = r#"-----BEGIN CERTIFICATE-----
MIIDNzCCAh+gAwIBAgIUO4u4PNAVwpLIDrRBU/Mb4Hnv+4AwDQYJKoZIhvcNAQEL
BQAwFDESMBAGA1UEAwwJbG9jYWxob3N0MCAXDTI2MTIxOTE2MTk1NloYDzIxMjYx
MTI1MTYxOTU2WjAUMRIwEAYDVQQDDAlsb2NhbGhvc3QwggEiMA0GCSqGSIb3DQEB
AQUAA4IBDwAwggEKAoIBAQDBABleFU8IKzqWp0Plalo6eYVpy/yuk6Kps77+xRRV
6xEICX2yyKXNxxAY1g0Hfba9Kvx+hJJ4VpVRrKu4P/yYH5acDjZsQYIVFHotrdmu
0hh7fOpmUJeNqvsiuWEz6/KS3n4v6i3fhnE0pmUz48SekoR9KxuAzBlo+5C8VeZ2
PlBSbSpHEVeTJSAWkJIMDicSbYsTRQydt5kImUsv7OiukwvlD+z79QAbDwBfnQgX
a5FaLSlxRtmjlLKGDHAao0jWuQc57wiYmE74ovqlLcDvlofwHQfLZjqkXhMFOU5l
f1zynqudFkgKcXIjjdrSDFFvp08zVfFyqh/FiCPavr5JAgMBAAGjfzB9MB0GA1Ud
DgQWBBQ7dNNjT9ZFfhDxWdF7zvgDogHYejAfBgNVHSMEGDAWgBQ7dNNjT9ZFfhDx
WdF7zvgDogHYejAaBgNVHREEEzARgglsb2NhbGhvc3SHBH8AAAEwDwYDVR0TAQH/
BAUwAwEB/zAOBgNVHQ8BAf8EBAMCAYYwDQYJKoZIhvcNAQELBQADggEBAJCCLuzq
Ny7ENFKrVvLddBQ0OtFmhr44/ZBn6QbFA0MWf4wKa+8ulGSTlMc0HzrmQJaZJbnb
h7fGLR+cQdZhJcHtlYbuR0chObG11S8c/pqCYXULy5/sQ6XE2uvjCq/uY0wwwmKh
zmsCUmqcR5Y8FtSHRmLc8zNmRZ7mSp6oeUojrMLbUZiwsayaGaWMJ36nSEz3nRsl
df3QI8NVY0UQm8yF86+8ta/UyI3FA03vDKOFsPQ6H+DoDpSdeetVj4B/V5kLVg8e
Y6xZiK9Z76jA2scuvK5rUVP67rQSOB/wWsq84Yvt0ip9+SMg6qNxbZw3lyh5APhL
8XsxdEEwFBMK384=
-----END CERTIFICATE-----
"#;

        /// The key the test peer answers with.
        const KEY: &str = r#"-----BEGIN PRIVATE KEY-----
MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQDBABleFU8IKzqW
p0Plalo6eYVpy/yuk6Kps77+xRRV6xEICX2yyKXNxxAY1g0Hfba9Kvx+hJJ4VpVR
rKu4P/yYH5acDjZsQYIVFHotrdmu0hh7fOpmUJeNqvsiuWEz6/KS3n4v6i3fhnE0
pmUz48SekoR9KxuAzBlo+5C8VeZ2PlBSbSpHEVeTJSAWkJIMDicSbYsTRQydt5kI
mUsv7OiukwvlD+z79QAbDwBfnQgXa5FaLSlxRtmjlLKGDHAao0jWuQc57wiYmE74
ovqlLcDvlofwHQfLZjqkXhMFOU5lf1zynqudFkgKcXIjjdrSDFFvp08zVfFyqh/F
iCPavr5JAgMBAAECggEAF8YEGe18hnhSt3eDmskSs7S/3RQaPEPly8sfGgFbO6kg
uDF5GRJzsAkW/8QwJy3SWnNm1kvMwgOCUaT4IxJIslFjyzXJ+ORJ2oBi+2j4kTsC
doWg1vkS7gmzdSfKJCvqfbJn702EmI3WOILNoQprsA/Cv6tVcDRT5fVk8voO0R4t
kT+4ehfMuSMvS+VBfOC/LImYd2ltU80pD4MWLpt8sKbM2LzyPGUUOwFOMVPUT0EW
T0VItdlONsr35fOF4GRM4v79UZ9fgsBeMYDeYoKFxXdDbr9RBDHCGtf/mXLrCFC+
yV8PPBDJwUkEMsPaugJ+y6BsC4aBvuzXg/pUzR11XQKBgQDpjkCoVZ/O2u6tfccG
sa5e7wqxqHaRjsb8cApVcdlFx0tvvBnhc38Byw0z2fW+CXf8d2KxP8BvVysGMV/b
5D+i4rIUFqkrQTFsNAnSMc/WOAZm1BhG/tfOfD+tQlCiE+gHMXTB96EGaLyVmO6y
QjldQA0SSTMMRx9cwySJTBaSJQKBgQDTjCNiImXAR8QlK5xFk0XxbwB6ziueOivQ
Ue6Wjcxe8u8eaAa33/mZwJcPKvMZeDp0fTMiYrGEavYN8RIHp0TjF34ap6OZlejL
UkCLHgahL6NRbgBF/tWW+NtyuaP+iBg5QAHVcSozXfY8SzJhQjHjhop60T206kLJ
QyIaOt3YVQKBgQDQj0onyAZj9tcqL+Y5kRNQDRA0o2X2B1Sj+f0QXhESoaw4g/Vs
gPGKjWMlyV4LrHLsDUQhWfeitWljJ1Ydi05USzGQhMfeK2JR6IpYnEinV/JHguCH
DW1zIzrNoilVAoexXLWRvGqbyY2V3TJSFpcZMWg6ywj9zskv0cbfoAWLzQKBgD1j
a1ks9i4IJWlL8HtYM3HObms0rP+rjc9UF1JlL6tWAAHo2ho9yqbNdoiWRBleBEiN
lGskDLOKfoCpNjw2VA06YgPGJfmJwRZPdh9oxS+9LT2SGE43ly/KY5Q1Ptu8Dpt+
cYnI3yAs4im5AJOsq+GEx2bAlZGMcXkKHDlUX9BJAoGBAJ8ZkcdRZo98XDiy2VVe
aII/u66M6SxU3k+xVv/yKPitCGs7ZlGdgpDGsmbr71KrG6M+mutbPUD+civm/khG
XZkzbXpj7317iLEBvylwSC0Pxu4EjkAvjR9gvO+8thUooymDjlFAkyt+uqgfcRun
uOQh/4bg+gOCjA4E1MLI9yFJ
-----END PRIVATE KEY-----
"#;

        /// A certificate and key a test peer presents, removed with the guard.
        struct Fixture {
            directory: PathBuf,
        }

        impl Fixture {
            fn new() -> Fixture {
                let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("target")
                    .join(format!(
                        "tls-http-{}-{}",
                        std::process::id(),
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap()
                            .subsec_nanos()
                    ));
                fs::create_dir_all(&directory).expect("create the peer fixture folder");
                fs::write(directory.join("certificate.pem"), CERTIFICATE)
                    .expect("write the peer certificate");
                fs::write(directory.join("key.pem"), KEY).expect("write the peer key");
                Fixture { directory }
            }

            fn certificate(&self) -> PathBuf {
                self.directory.join("certificate.pem")
            }

            fn key(&self) -> PathBuf {
                self.directory.join("key.pem")
            }
        }

        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.directory);
            }
        }

        /// Answer one encrypted request and close the connection.
        fn serve(peer: TcpStream, certificate: &Path, key: &Path, answer: &[u8]) {
            // SAFETY: the method table is a static table owned by the TLS library.
            let method = unsafe { TLS_server_method() };
            // SAFETY: the method table outlives the context built from it.
            let context = unsafe { SSL_CTX_new(method) };
            assert!(!context.is_null(), "the peer context did not start");
            let certificate = CString::new(certificate.to_str().unwrap()).unwrap();
            let key = CString::new(key.to_str().unwrap()).unwrap();
            // SAFETY: the context is live and the file holds PEM certificate text.
            assert_eq!(
                unsafe { SSL_CTX_use_certificate_chain_file(context, certificate.as_ptr()) },
                1,
                "the peer certificate did not load"
            );
            // SAFETY: the context is live, the file holds a PEM key and the
            // file type is a constant.
            assert_eq!(
                unsafe { SSL_CTX_use_PrivateKey_file(context, key.as_ptr(), PEM_FILE) },
                1,
                "the peer key did not load"
            );
            // SAFETY: the context is live.
            let ssl = unsafe { SSL_new(context) };
            assert!(!ssl.is_null(), "the peer connection did not start");
            // SAFETY: the descriptor belongs to the peer and outlives the connection.
            assert_eq!(unsafe { SSL_set_fd(ssl, peer.as_raw_fd()) }, 1);
            // SAFETY: the connection is bound to a live descriptor.
            assert_eq!(
                unsafe { SSL_accept(ssl) },
                1,
                "the encrypted handshake did not complete"
            );
            let mut request = Vec::new();
            let mut block = [0u8; 1024];
            loop {
                // SAFETY: the connection is live and the buffer holds the block size.
                let count = unsafe { SSL_read(ssl, block.as_mut_ptr(), block.len() as i32) };
                assert!(count > 0, "the peer sent no request");
                request.extend_from_slice(&block[..count as usize]);
                if request.windows(4).any(|window| window == b"\r\n\r\n")
                    || request.len() > 64 * 1024
                {
                    break;
                }
            }
            let request = String::from_utf8_lossy(&request).into_owned();
            assert!(request.starts_with("POST /v1/answer HTTP/1.1\r\n"));
            assert!(request.contains("Host: localhost:"));
            assert!(request.contains("Authorization: Bearer test\r\n"));
            assert!(request.contains("Content-Length: 2\r\n"));
            // SAFETY: the connection is live and the buffer is valid for the whole length.
            assert_eq!(
                unsafe { SSL_write(ssl, answer.as_ptr(), answer.len() as i32) },
                answer.len() as i32
            );
            // SAFETY: both handles are live; the shutdown closes the peer
            // direction and the free releases both objects.
            unsafe {
                SSL_shutdown(ssl);
                SSL_free(ssl);
                SSL_CTX_free(context);
            }
        }

        #[test]
        fn an_encrypted_peer_is_reached_and_answered() {
            let _env_guard = SSL_CERT_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let fixture = Fixture::new();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let certificate = fixture.certificate();
            let key = fixture.key();
            let answer = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello".to_vec();
            let served = answer.clone();
            let peer = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                serve(stream, &certificate, &key, &served);
            });
            std::env::set_var("SSL_CERT_FILE", fixture.certificate());
            let reply = send(&Request {
                verb: "POST",
                host: "localhost",
                port,
                path: "/v1/answer",
                headers: &[("Authorization", "Bearer test")],
                body: b"{}",
                connect_timeout: Duration::from_secs(10),
                timeout: Duration::from_secs(10),
                max_reply: 4096,
            });
            std::env::remove_var("SSL_CERT_FILE");
            peer.join().unwrap();
            let reply = reply.expect("the encrypted peer answered");
            assert_eq!(reply.code, 200);
            assert_eq!(reply.body, b"hello");
        }

        #[test]
        fn a_request_head_names_the_peer_and_its_body() {
            let request = Request {
                verb: "POST",
                host: "peer.example",
                port: 443,
                path: "/v1/answer",
                headers: &[("Authorization", "Bearer test")],
                body: b"{}",
                connect_timeout: Duration::from_secs(10),
                timeout: Duration::from_secs(10),
                max_reply: 4096,
            };
            assert_eq!(
                String::from_utf8(head(&request)).unwrap(),
                "POST /v1/answer HTTP/1.1\r\nHost: peer.example:443\r\nConnection: close\r\nAccept: application/json\r\nContent-Length: 2\r\nAuthorization: Bearer test\r\n\r\n"
            );
        }

        #[test]
        fn an_answer_status_is_read_from_its_first_line() {
            assert_eq!(status_code(b"HTTP/1.1 200 OK\r\n\r\n"), Some(200));
            assert_eq!(status_code(b"HTTP/1.1 503 Peer busy\r\n\r\n"), Some(503));
            assert_eq!(status_code(b"HTTP/1.1 200"), None);
        }

        #[test]
        fn an_answer_body_is_framed_by_its_headers() {
            assert!(matches!(
                framing(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n"),
                Framing::Length(7)
            ));
            assert!(matches!(
                framing(b"HTTP/1.1 200 OK\r\ntransfer-encoding: Chunked\r\n\r\n"),
                Framing::Chunked
            ));
            assert!(matches!(
                framing(b"HTTP/1.1 200 OK\r\n\r\n"),
                Framing::UntilEnd
            ));
        }

        #[test]
        fn a_chunked_answer_is_decoded() {
            let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
            let head = raw
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .unwrap()
                + 4;
            assert!(chunked_complete(raw, head));
            assert_eq!(dechunk(raw, head).unwrap(), b"hello world");
            let cut = &raw[..head + 8];
            assert!(!chunked_complete(cut, head));
            assert!(dechunk(cut, head).is_none());
        }

        #[test]
        fn an_unreachable_encrypted_peer_is_reported() {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            drop(listener);
            let error = send(&Request {
                verb: "POST",
                host: "127.0.0.1",
                port,
                path: "/v1/answer",
                headers: &[],
                body: b"{}",
                connect_timeout: Duration::from_secs(10),
                timeout: Duration::from_secs(10),
                max_reply: 4096,
            })
            .expect_err("a closed port has no peer");
            assert!(error.starts_with("Cannot reach the endpoint"), "{error}");
        }

        #[test]
        fn this_build_can_open_an_encrypted_connection() {
            assert!(super::super::available());
        }

        #[test]
        fn an_encrypted_call_aborts_promptly_when_cancelled() {
            let _env_guard = SSL_CERT_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let fixture = Fixture::new();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let certificate = fixture.certificate();
            let key = fixture.key();
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            let peer = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                // Complete the TLS handshake and read request headers + body, then
                // intentionally stall until the test releases the server.
                let method = unsafe { TLS_server_method() };
                let context = unsafe { SSL_CTX_new(method) };
                let cert_c = CString::new(certificate.to_str().unwrap()).unwrap();
                let key_c = CString::new(key.to_str().unwrap()).unwrap();
                assert_eq!(
                    unsafe { SSL_CTX_use_certificate_chain_file(context, cert_c.as_ptr()) },
                    1
                );
                assert_eq!(
                    unsafe { SSL_CTX_use_PrivateKey_file(context, key_c.as_ptr(), PEM_FILE) },
                    1
                );
                let ssl = unsafe { SSL_new(context) };
                assert_eq!(unsafe { SSL_set_fd(ssl, stream.as_raw_fd()) }, 1);
                assert_eq!(unsafe { SSL_accept(ssl) }, 1);
                let mut req = Vec::new();
                let mut block = [0u8; 1024];
                while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = unsafe { SSL_read(ssl, block.as_mut_ptr(), block.len() as i32) };
                    if n <= 0 {
                        break;
                    }
                    req.extend_from_slice(&block[..n as usize]);
                }
                let head_end = req
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|p| p + 4)
                    .unwrap_or(req.len());
                while req.len() < head_end + 2 {
                    let n = unsafe { SSL_read(ssl, block.as_mut_ptr(), block.len() as i32) };
                    if n <= 0 {
                        break;
                    }
                    req.extend_from_slice(&block[..n as usize]);
                }
                assert_eq!(&req[head_end..head_end + 2], b"{}", "HTTPS POST body must be sent");
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
                unsafe {
                    SSL_shutdown(ssl);
                    SSL_free(ssl);
                    SSL_CTX_free(context);
                }
            });

            std::env::set_var("SSL_CERT_FILE", fixture.certificate());
            let cancel = std::sync::Arc::new(AtomicBool::new(false));
            let cancel_trigger = cancel.clone();
            let trigger = thread::spawn(move || {
                thread::sleep(Duration::from_millis(120));
                cancel_trigger.store(true, Ordering::Relaxed);
            });
            let t0 = Instant::now();
            let err = super::super::send_cancellable(
                &Request {
                    verb: "POST",
                    host: "localhost",
                    port,
                    path: "/v1/answer",
                    headers: &[("Authorization", "Bearer test")],
                    body: b"{}",
                    connect_timeout: Duration::from_secs(5),
                    timeout: Duration::from_secs(10),
                    max_reply: 4096,
                },
                &cancel,
            )
            .expect_err("cancelled HTTPS call must abort");
            let elapsed = t0.elapsed();
            std::env::remove_var("SSL_CERT_FILE");
            let _ = release_tx.send(());
            trigger.join().unwrap();
            peer.join().unwrap();
            assert_eq!(err, "Cancelled");
            assert!(
                elapsed < Duration::from_secs(2),
                "HTTPS cancellation must abort promptly, took {elapsed:?}"
            );
        }
    }
}
