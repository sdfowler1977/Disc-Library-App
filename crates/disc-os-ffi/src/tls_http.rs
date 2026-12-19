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
    /// The response body.
    pub body: Vec<u8>,
}

/// Whether this build can open an encrypted connection.
pub fn available() -> bool {
    cfg!(any(windows, target_os = "linux"))
}

/// Send one request over an encrypted connection and read the answer.
pub fn send(request: &Request<'_>) -> Result<Reply, String> {
    #[cfg(windows)]
    {
        winhttp::send(request)
    }
    #[cfg(target_os = "linux")]
    {
        system_tls::send(request)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = request;
        Err("The encrypted transport is not available in this build".into())
    }
}

#[cfg(windows)]
mod winhttp {
    use super::{Reply, Request};
    use std::{ffi::c_void, ptr, time::Duration};

    type Handle = *mut c_void;

    const ACCESS_TYPE_NO_PROXY: u32 = 1;
    const FLAG_SECURE: u32 = 0x0080_0000;
    const OPTION_DISABLE_FEATURE: u32 = 63;
    const DISABLE_COOKIES: u32 = 0x0000_0001;
    const DISABLE_REDIRECTS: u32 = 0x0000_0002;
    const QUERY_STATUS_CODE: u32 = 19;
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

    pub(super) fn send(request: &Request<'_>) -> Result<Reply, String> {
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
        let mut disabled = DISABLE_COOKIES | DISABLE_REDIRECTS;
        // SAFETY: the session handle is live and the buffer holds one flag
        // word of the size it reports.
        if unsafe {
            WinHttpSetOption(
                session.0,
                OPTION_DISABLE_FEATURE,
                &mut disabled as *mut u32 as *mut c_void,
                std::mem::size_of::<u32>() as u32,
            )
        } == 0
        {
            return Err(failed("The encrypted transport could not be restricted"));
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
        let request_handle = Owned(opened);

        let mut headers: Vec<u16> = Vec::new();
        for (name, value) in request.headers {
            headers.extend_from_slice(&wide(&format!("{name}: {value}\r\n")));
        }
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
        // SAFETY: the request handle is live, the header buffer is a
        // NUL-terminated wide string or null with a zero length, the body
        // buffer is valid for the body length or null, and the context is
        // unused.
        if unsafe {
            WinHttpSendRequest(
                request_handle.0,
                header_text,
                headers.len() as u32,
                body_text,
                request.body.len() as u32,
                request.body.len() as u32,
                0,
            )
        } == 0
        {
            return Err(failed("The encrypted request could not be sent"));
        }
        // SAFETY: the request handle is live and the reserved argument is null.
        if unsafe { WinHttpReceiveResponse(request_handle.0, ptr::null_mut()) } == 0 {
            return Err(failed("The peer did not answer"));
        }

        let mut code = 0u32;
        let mut size = std::mem::size_of::<u32>() as u32;
        // SAFETY: the request handle is live, the name argument is null, and
        // the buffer holds one number whose size is reported back.
        if unsafe {
            WinHttpQueryHeaders(
                request_handle.0,
                QUERY_STATUS_CODE | QUERY_FLAG_NUMBER,
                ptr::null(),
                &mut code as *mut u32 as *mut c_void,
                &mut size,
                ptr::null_mut(),
            )
        } == 0
        {
            return Err(failed("The peer answer carried no status"));
        }

        let mut body = Vec::new();
        let mut block = [0u8; READ_BLOCK];
        while body.len() < request.max_reply {
            let mut available = 0u32;
            // SAFETY: the request handle is live and the buffer holds one count.
            if unsafe { WinHttpQueryDataAvailable(request_handle.0, &mut available) } == 0 {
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
                    request_handle.0,
                    block.as_mut_ptr().cast(),
                    count as u32,
                    &mut read,
                )
            } == 0
            {
                return Err(failed("The peer answer could not be read"));
            }
            if read == 0 {
                break;
            }
            body.extend_from_slice(&block[..read as usize]);
        }
        Ok(Reply {
            code: u16::try_from(code).unwrap_or(0),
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
    };

    const SSL_VERIFY_PEER: i32 = 0x01;
    const X509_V_OK: isize = 0;
    const SSL_CTRL_SET_TLSEXT_HOSTNAME: i32 = 55;
    const TLSEXT_NAMETYPE_HOST_NAME: i32 = 0;
    const SSL_CTRL_SET_MIN_PROTO_VERSION: i32 = 123;
    const SSL_CTRL_SET_MAX_PROTO_VERSION: i32 = 124;
    const TLS_VERSION_1_2: i32 = 0x0303;
    const TLS_VERSION_1_3: i32 = 0x0304;
    const SSL_ERROR_ZERO_RETURN: i32 = 6;
    const HEAD_LIMIT: usize = 64 * 1024;
    const READ_BLOCK: usize = 16 * 1024;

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
        fn open(socket: &TcpStream, request: &Request<'_>) -> Result<Connection, String> {
            let host = CString::new(request.host).map_err(|_| "The endpoint host is not valid")?;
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
            // C string; the name type is a constant.
            unsafe {
                SSL_ctrl(
                    ssl,
                    SSL_CTRL_SET_TLSEXT_HOSTNAME,
                    TLSEXT_NAMETYPE_HOST_NAME as isize,
                    host.as_ptr().cast_mut().cast(),
                );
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

        /// Read one complete answer, bounded by the caller's size limit.
        fn answer(&self, limit: usize) -> Result<Reply, String> {
            let mut raw = Vec::new();
            let head_end = loop {
                if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break end + 4;
                }
                if raw.len() >= HEAD_LIMIT {
                    return Err("The peer sent an incomplete answer".into());
                }
                let mut block = [0u8; READ_BLOCK];
                let count = self.read(&mut block)?;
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
                            if self.read_block(&mut raw, limit)? == 0 {
                                break;
                            }
                        }
                        raw[head_end..].to_vec()
                    }
                    Framing::Chunked => {
                        while !chunked_complete(&raw, head_end) {
                            if self.read_block(&mut raw, limit)? == 0 {
                                break;
                            }
                        }
                        dechunk(&raw, head_end).ok_or("The peer sent an incomplete answer")?
                    }
                    Framing::UntilEnd => {
                        while self.read_block(&mut raw, limit)? > 0 {}
                        raw[head_end..].to_vec()
                    }
                }
            };
            Ok(Reply { code, body })
        }

        /// Read one block of answer data, stopping at the size limit.
        fn read_block(&self, raw: &mut Vec<u8>, limit: usize) -> Result<usize, String> {
            if raw.len() >= limit {
                return Ok(0);
            }
            let mut block = [0u8; READ_BLOCK];
            let count = self.read(&mut block)?.min(limit - raw.len());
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

    pub(super) fn send(request: &Request<'_>) -> Result<Reply, String> {
        let addresses = (request.host, request.port)
            .to_socket_addrs()
            .map_err(|e| format!("Cannot reach the endpoint: {e}"))?;
        let address = addresses
            .into_iter()
            .next()
            .ok_or("The endpoint has no address")?;
        let socket = TcpStream::connect_timeout(&address, request.connect_timeout)
            .map_err(|e| format!("Cannot reach the endpoint: {e}"))?;
        socket
            .set_read_timeout(Some(request.timeout))
            .map_err(|e| e.to_string())?;
        socket
            .set_write_timeout(Some(request.timeout))
            .map_err(|e| e.to_string())?;
        let connection = Connection::open(&socket, request)?;
        connection.write(&head(request))?;
        let reply = connection.answer(request.max_reply)?;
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
    }
}
