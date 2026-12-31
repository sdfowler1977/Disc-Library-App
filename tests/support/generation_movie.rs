//! Matched texture and motion with one or two actual compression passes.
use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::Mp4Writer,
    types::{MediaTags, MemoryPolicy},
};
use std::path::Path;

pub fn encode(source: &Path, first: Option<u8>, second: u8) {
    const W: usize = 128;
    const H: usize = 96;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let encoder = |qp| {
        let mut c = H264EncoderConfig::new(W, H, 25, 0);
        c.rate_control = RateControlMode::Cqp { qp };
        c.qp_min = qp;
        c.qp_max = qp;
        c.keyframe_interval = 8;
        RealH264Encoder::with_config(c)
    };
    let mut prior = encoder(first.unwrap_or(second));
    let mut decoder = BaselineH264Decoder::from_avcc(&prior.avcc_record()).unwrap();
    let mut final_encoder = encoder(second);
    let mut writer =
        Mp4Writer::create(source, W as u32, H as u32, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(final_encoder.avcc_record());
    let c = vec![128u8; W * H / 4];
    for n in 0..12 {
        let pts = n * 40000;
        let mut y: Vec<u8> = (0..W * H)
            .map(|i| {
                let x = (i % W + n as usize) % W;
                let row = i / W;
                let detail = ((x * 17 + row * 71 + x * row * 3) % 47) as i32 - 23;
                (118.0
                    + 47.0 * (x as f64 / 6.7).sin()
                    + 32.0 * (row as f64 / 10.4).cos()
                    + detail as f64) as u8
            })
            .collect();
        if first.is_some() {
            let (encoded, _) = prior
                .try_encode_yuv420p(&topo, &y, &c, &c, pts, n % 4 == 0)
                .unwrap();
            y = decoder.decode_avcc_sample(&encoded.avcc_sample).unwrap().y;
        }
        let (encoded, _) = final_encoder
            .try_encode_yuv420p(&topo, &y, &c, &c, pts, n % 8 == 0)
            .unwrap();
        writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
}
