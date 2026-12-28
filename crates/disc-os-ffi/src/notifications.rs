//! Local wall clock and desktop submission. No process or network transport.
use std::time::Duration;

#[derive(Clone, Copy)]
pub struct LocalTime {
    pub year: i32,
    pub month: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
}

#[cfg(target_os = "linux")]
pub fn local_time() -> Option<LocalTime> {
    // struct tm on the supported 64-bit Linux ABIs, including the zone fields.
    #[repr(C)]
    struct Calendar {
        sec: i32,
        min: i32,
        hour: i32,
        day: i32,
        month: i32,
        year: i32,
        weekday: i32,
        yearday: i32,
        daylight: i32,
        offset: std::ffi::c_long,
        zone: *const std::ffi::c_char,
    }
    extern "C" {
        fn localtime_r(seconds: *const i64, calendar: *mut Calendar) -> *mut Calendar;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs() as i64;
    let mut calendar = std::mem::MaybeUninit::uninit();
    // SAFETY: time_t is 64 bits on the target ABIs. The OS writes a complete
    // calendar into our storage on success. We never dereference the zone.
    let t = unsafe {
        if localtime_r(&now, calendar.as_mut_ptr()).is_null() {
            return None;
        }
        calendar.assume_init()
    };
    Some(LocalTime {
        year: t.year + 1900,
        month: (t.month + 1) as u16,
        day: t.day as u16,
        hour: t.hour as u16,
        minute: t.min as u16,
    })
}

#[cfg(windows)]
pub fn local_time() -> Option<LocalTime> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(time: *mut [u16; 8]);
    }
    let mut time = [0; 8];
    // SAFETY: SYSTEMTIME is eight contiguous WORDs and the pointer is writable.
    unsafe { GetLocalTime(&mut time) };
    Some(LocalTime {
        year: i32::from(time[0]),
        month: time[1],
        day: time[3],
        hour: time[4],
        minute: time[5],
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn local_time() -> Option<LocalTime> {
    None
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Success means accepted by the local service. Display and playback remain
/// subject to the desktop's focus, accessibility and audio preferences.
pub fn submit(title: &str, body: &str, sound: bool, bus_timeout: Duration) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    return crate::fs::desktop_notification(title, &escaped(body), sound, bus_timeout);
    #[cfg(windows)]
    {
        let _ = bus_timeout;
        toast::submit(title, body, sound)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    Err("Desktop notifications are unavailable".into())
}

#[cfg(windows)]
mod toast {
    use crate::capture_win::{
        ck, g, vcall, winrt_factory, Com, WindowsCreateString, WindowsDeleteString, G, P,
    };
    use std::ptr::null_mut;
    const ID: &str = "DiscLibrary.Desktop";
    const XML: G = g(0xf7f3a506_1e87_42d6_bcfb_b8c809fa5494);
    const XML_IO: G = g(0x6cd0e74e_ee65_4489_9ebf_ca43e87ba637);
    const FACTORY: G = g(0x04124b20_82c6_4229_b109_fd9ed4662b53);
    const MANAGER: G = g(0x50ac103f_d235_4598_bbef_98fe4d1a3ad4);
    const MIRRORING: G = g(0x31e8aed8_8141_4f99_bc0a_c4ed21297d77);

    #[link(name = "advapi32")]
    extern "system" {
        fn RegSetKeyValueW(
            key: isize,
            sub: *const u16,
            name: *const u16,
            kind: u32,
            data: *const u8,
            bytes: u32,
        ) -> i32;
    }
    #[link(name = "runtimeobject")]
    extern "system" {
        fn RoInitialize(model: u32) -> i32;
        fn RoUninitialize();
        fn RoActivateInstance(class: P, instance: *mut P) -> i32;
    }

    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            // SAFETY: balanced with a successful RoInitialize on this thread.
            unsafe { RoUninitialize() };
        }
    }
    struct Text(P);
    impl Text {
        fn new(value: &str) -> Result<Self, String> {
            let units: Vec<u16> = value.encode_utf16().collect();
            let len = units.len().try_into().map_err(|_| "Message too long")?;
            let mut handle = null_mut();
            // SAFETY: the OS copies len UTF-16 units and returns an owned HSTRING.
            ck(
                unsafe { WindowsCreateString(units.as_ptr(), len, &mut handle) },
                "Notification text",
            )?;
            Ok(Self(handle))
        }
    }
    impl Drop for Text {
        fn drop(&mut self) {
            // SAFETY: Text owns this string handle.
            unsafe { WindowsDeleteString(self.0) };
        }
    }

    fn interface(object: &Com, iid: &G) -> Result<Com, String> {
        let mut result = Com::default();
        // IUnknown::QueryInterface, slot 0 on every live inspectable.
        ck(
            vcall!(object, 0, *const G => iid, *mut P => &mut result.0),
            "Notification interface",
        )?;
        Ok(result)
    }

    pub(super) fn submit(title: &str, body: &str, sound: bool) -> Result<(), String> {
        // Non-packaged installations need a local app identity. Set only our
        // display name, leaving system notification permissions untouched.
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<_>>();
        let key = wide(&format!(r"Software\Classes\AppUserModelId\{ID}"));
        let label = wide("Disc Library");
        // SAFETY: HKEY_CURRENT_USER, terminated names and REG_SZ including NUL.
        let status = unsafe {
            RegSetKeyValueW(
                -2147483647,
                key.as_ptr(),
                wide("DisplayName").as_ptr(),
                1,
                label.as_ptr().cast(),
                (label.len() * 2) as u32,
            )
        };
        if status != 0 {
            return Err(format!("Notification registration error {status}"));
        }
        // SAFETY: MTA on worker threads, retry STA if the UI owns this thread.
        let hr = unsafe { RoInitialize(1) };
        let hr = if hr == 0x80010106u32 as i32 {
            unsafe { RoInitialize(0) }
        } else {
            hr
        };
        ck(hr, "Notification runtime")?;
        let _apartment = Apartment;
        let class = Text::new("Windows.Data.Xml.Dom.XmlDocument")?;
        let mut document = Com::default();
        // SAFETY: class is a valid HSTRING, document owns the returned IInspectable.
        ck(
            unsafe { RoActivateInstance(class.0, &mut document.0) },
            "Toast document",
        )?;
        let loader = interface(&document, &XML_IO)?;
        let xml = interface(&document, &XML)?;
        let audio = if sound {
            ""
        } else {
            r#"<audio silent="true"/>"#
        };
        let content = Text::new(&format!(
            r#"<toast><visual><binding template="ToastGeneric"><text>{}</text><text>{}</text></binding></visual>{audio}</toast>"#,
            super::escaped(title),
            super::escaped(body)
        ))?;
        // IXmlDocumentIO::LoadXml follows the six IInspectable slots.
        ck(vcall!(loader, 6, P => content.0), "Toast content")?;
        let factory = winrt_factory("Windows.UI.Notifications.ToastNotification", &FACTORY)?;
        let mut toast = Com::default();
        // IToastNotificationFactory::CreateToastNotification takes IXmlDocument.
        ck(
            vcall!(factory, 6, P => xml.0, *mut P => &mut toast.0),
            "Toast creation",
        )?;
        let local = interface(&toast, &MIRRORING)?;
        // IToastNotification3::put_NotificationMirroring(Disabled).
        ck(vcall!(local, 7, i32 => 1), "Local notification")?;
        let manager = winrt_factory(
            "Windows.UI.Notifications.ToastNotificationManager",
            &MANAGER,
        )?;
        let app = Text::new(ID)?;
        let mut notifier = Com::default();
        // IToastNotificationManagerStatics::CreateToastNotifierWithId and
        // IToastNotifier::Show both return HRESULT and borrow their inputs.
        ck(
            vcall!(manager, 7, P => app.0, *mut P => &mut notifier.0),
            "Notification service",
        )?;
        ck(vcall!(notifier, 6, P => toast.0), "Desktop notification")
    }
}
