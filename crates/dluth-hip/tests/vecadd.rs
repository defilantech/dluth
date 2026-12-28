//! HIP GPU tests. They need an AMD GPU matching `BUILT_FOR` (`gfx1151`).

use dluth_core::Backend;
use dluth_hip::probe::{pattern_sum, Probe};
use dluth_hip::{HipDevice, HipError, Module, BUILT_FOR, KERNELS_HSACO};
use std::ffi::c_void;

fn to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn vecadd_round_trip_matches_cpu() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    dev.preflight(BUILT_FOR).unwrap();
    let n = 1_000_003usize; // not a multiple of the block size
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32).collect();
    let (da, db, dc) = (dev.alloc(n * 4).unwrap(), dev.alloc(n * 4).unwrap(), dev.alloc(n * 4).unwrap());
    dev.upload(&da, &to_bytes(&a)).unwrap();
    dev.upload(&db, &to_bytes(&b)).unwrap();

    // Load from a copy that is gone before the kernel runs: a module must not depend on the
    // caller keeping the image bytes around.
    let scratch = KERNELS_HSACO.to_vec();
    let from_copy = Module::load(&dev, &scratch).unwrap();
    drop(scratch);
    drop(from_copy);
    let scratch = KERNELS_HSACO.to_vec();
    let module = Module::load(&dev, &scratch).unwrap();
    drop(scratch);

    let (mut pa, mut pb, mut pc, mut pn) = (da.handle, db.handle, dc.handle, n as i32);
    let mut args = [
        &mut pa as *mut u64 as *mut c_void,
        &mut pb as *mut u64 as *mut c_void,
        &mut pc as *mut u64 as *mut c_void,
        &mut pn as *mut i32 as *mut c_void,
    ];
    let blocks = n.div_ceil(256) as u32;
    // SAFETY: the argument list matches `vecadd_f32(const float*, const float*, float*, int)`,
    // and the three buffers each hold `n` floats.
    unsafe { module.launch("vecadd_f32", (blocks, 1, 1), (256, 1, 1), &mut args).unwrap() };
    dev.synchronize().unwrap();

    let mut out = vec![0u8; n * 4];
    dev.download(&dc, &mut out).unwrap();
    let got: Vec<f32> = out.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let mut want = vec![0.0f32; n];
    dluth_kernels::cpu::vecadd(&a, &b, &mut want);
    let first_bad = got.iter().zip(&want).position(|(g, w)| g.to_bits() != w.to_bits());
    assert_eq!(
        first_bad,
        None,
        "first mismatch: got {:?}, want {:?}",
        first_bad.map(|i| got[i]),
        first_bad.map(|i| want[i])
    );
}

#[test]
fn preflight_refuses_other_architectures() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    assert_eq!(dev.gcn_arch(), BUILT_FOR);
    let e = dev.preflight("gfx942").unwrap_err();
    assert!(matches!(e, HipError::ArchMismatch { ref device, built_for: "gfx942" } if device == BUILT_FOR));
    let s = e.to_string();
    assert!(s.contains(BUILT_FOR) && s.contains("gfx942"), "{s}");
}

#[test]
fn embedded_kernels_load_after_the_architecture_check() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    Module::load_embedded(&dev).unwrap();
}

#[test]
fn unknown_kernel_name_is_a_typed_error() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    let module = Module::load(&dev, KERNELS_HSACO).unwrap();
    // SAFETY: the kernel does not exist, so nothing is launched.
    let e = unsafe { module.launch("does_not_exist", (1, 1, 1), (1, 1, 1), &mut []) }.unwrap_err();
    let s = e.to_string();
    assert!(matches!(e, HipError::Driver { call: "hipModuleGetFunction", .. }) && s.contains("does_not_exist"), "{s}");
}

#[test]
fn images_that_are_not_a_complete_hsaco_are_refused_before_the_driver_sees_them() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    for (image, why) in [
        (&b"this is not an hsaco\0"[..], "text"),
        (&b""[..], "empty"),
        (&KERNELS_HSACO[..100], "cut inside the header area"),
        (&KERNELS_HSACO[..KERNELS_HSACO.len() - 1], "one byte short"),
    ] {
        let e = Module::load(&dev, image).err().unwrap_or_else(|| panic!("{why}: load must fail"));
        assert!(matches!(e, HipError::NotAnHsaco(_)), "{why}: {e}");
    }
}

#[test]
fn freed_and_foreign_buffers_are_refused() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    let buf = dev.alloc(16).unwrap();
    dev.free(buf).unwrap();
    assert!(matches!(dev.free(buf), Err(dluth_core::CoreError::Backend(_))));
    assert!(matches!(dev.upload(&buf, &[0; 4]), Err(dluth_core::CoreError::Backend(_))));
    assert!(matches!(dev.download(&buf, &mut [0; 4]), Err(dluth_core::CoreError::Backend(_))));
    let forged = dluth_core::Buffer { bytes: 1 << 20, handle: 0x1000 };
    assert!(matches!(dev.upload(&forged, &[0; 4]), Err(dluth_core::CoreError::Backend(_))));
}

#[test]
fn a_buffer_cannot_be_made_to_look_bigger_than_it_is() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    let buf = dev.alloc(4).unwrap();
    let stretched = dluth_core::Buffer { bytes: 4096, handle: buf.handle };
    assert!(matches!(
        dev.upload(&stretched, &[0; 8]),
        Err(dluth_core::CoreError::OutOfBounds { bytes: 8, capacity: 4 })
    ));
    dev.free(buf).unwrap();
}

#[test]
fn impossible_allocations_are_errors() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    assert!(matches!(dev.alloc(1 << 46), Err(dluth_core::CoreError::Backend(_))));
    assert!(matches!(dev.alloc(0), Err(dluth_core::CoreError::Backend(_))));
    assert_eq!(dev.name(), "hip");
}

#[test]
fn device_copies_are_bounds_checked_like_the_cpu_backend() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    let buf = dev.alloc(4).unwrap();
    assert!(matches!(dev.upload(&buf, &[0; 5]), Err(dluth_core::CoreError::OutOfBounds { bytes: 5, capacity: 4 })));
    let mut out = [0u8; 5];
    assert!(matches!(dev.download(&buf, &mut out), Err(dluth_core::CoreError::OutOfBounds { bytes: 5, capacity: 4 })));
    dev.upload(&buf, &[1, 2, 3, 4]).unwrap();
    let mut out = [0u8; 4];
    dev.download(&buf, &mut out).unwrap();
    assert_eq!(out, [1, 2, 3, 4]);
}

#[test]
fn opening_a_device_that_does_not_exist_is_refused() {
    assert!(matches!(HipDevice::open(99), Err(HipError::NoDevice { ordinal: 99, .. })));
}

#[test]
fn timed_kernels_are_counted_by_name_and_blocks_and_only_while_timing() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    dev.preflight(BUILT_FOR).unwrap();
    let module = Module::load(&dev, KERNELS_HSACO).unwrap();
    let n = 1000usize;
    let (da, db, dc) = (dev.alloc(n * 4).unwrap(), dev.alloc(n * 4).unwrap(), dev.alloc(n * 4).unwrap());
    dev.upload(&da, &to_bytes(&vec![1.0; n])).unwrap();
    dev.upload(&db, &to_bytes(&vec![2.0; n])).unwrap();
    let run = |count: usize| {
        let (mut pa, mut pb, mut pc, mut pn) = (da.handle, db.handle, dc.handle, count as i32);
        let mut args = [
            &mut pa as *mut u64 as *mut c_void,
            &mut pb as *mut u64 as *mut c_void,
            &mut pc as *mut u64 as *mut c_void,
            &mut pn as *mut i32 as *mut c_void,
        ];
        let blocks = count.div_ceil(256) as u32;
        // SAFETY: arguments match `vecadd_f32` and the buffers hold `n >= count` floats.
        unsafe { module.launch("vecadd_f32", (blocks, 1, 1), (256, 1, 1), &mut args).unwrap() };
    };

    run(n);
    assert!(dev.kernel_times().is_empty());

    dev.time_kernels(true);
    run(n);
    run(n);
    run(300);
    let times = dev.kernel_times();
    assert_eq!(times.len(), 2, "{times:?}");
    let four = times[&("vecadd_f32".to_string(), 4)];
    let two = times[&("vecadd_f32".to_string(), 2)];
    assert_eq!((four.1, two.1), (2, 1));
    assert!(four.0 > std::time::Duration::ZERO && two.0 > std::time::Duration::ZERO);

    dev.time_kernels(true);
    assert!(dev.kernel_times().is_empty());
    dev.time_kernels(false);
    run(n);
    dev.synchronize().unwrap();
    assert!(dev.kernel_times().is_empty());

    let mut out = vec![0u8; n * 4];
    dev.download(&dc, &mut out).unwrap();
    assert!(out.as_chunks::<4>().0.iter().all(|c| f32::from_le_bytes(*c) == 3.0));
}

#[test]
fn hip_graph_captures_and_replays_across_updated_inputs() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernel = module.kernel("vecadd_f32").unwrap();
    let n = 512usize;
    let da = dev.alloc(n * 4).unwrap();
    let db = dev.alloc(n * 4).unwrap();
    let dc = dev.alloc(n * 4).unwrap();

    let (mut pa, mut pb, mut pc, mut count) = (da.handle, db.handle, dc.handle, n as i32);
    let mut args = [
        &mut pa as *mut u64 as *mut c_void,
        &mut pb as *mut u64 as *mut c_void,
        &mut pc as *mut u64 as *mut c_void,
        &mut count as *mut i32 as *mut c_void,
    ];
    dev.begin_capture().unwrap();
    // SAFETY: `vecadd_f32(const float*, const float*, float*, int)` reads/writes `n` floats.
    unsafe { kernel.launch((2, 1, 1), (256, 1, 1), &mut args).unwrap() };
    let exec = dev.end_capture().unwrap();

    for (av, bv) in [(1.5f32, 2.5f32), (-3.0f32, 10.25f32)] {
        let a_raw: Vec<u8> = (0..n).flat_map(|_| av.to_le_bytes()).collect();
        let b_raw: Vec<u8> = (0..n).flat_map(|_| bv.to_le_bytes()).collect();
        dev.upload(&da, &a_raw).unwrap();
        dev.upload(&db, &b_raw).unwrap();
        dev.launch_graph(&exec).unwrap();
        dev.synchronize().unwrap();
        let mut out = vec![0u8; n * 4];
        dev.download(&dc, &mut out).unwrap();
        assert!(out.as_chunks::<4>().0.iter().all(|c| f32::from_le_bytes(*c) == av + bv));
    }

    dev.destroy_graph(exec).unwrap();
    for b in [da, db, dc] {
        dev.free(b).unwrap();
    }
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn probe_fill_and_sum_match_cpu_pattern_sum() {
    let dev = HipDevice::open(0).expect("AMD GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let probe = Probe::new(&dev, &module).unwrap();

    let n = 1_000_000u64; // multiple of 4, spans multiple grids
    let want = pattern_sum(n);
    let buf = dev.alloc(n as usize * 4).unwrap();
    probe.fill(&buf, n).unwrap();

    for (blocks, threads) in [(16u32, 256u32), (256, 128), (1024, 256)] {
        let (got, _) = probe.sum(&buf, n, blocks, threads).unwrap();
        assert_eq!(got, want, "probe_sum_u32 mismatch for ({blocks}, {threads})");
        let (got_wide, _) = probe.sum_wide(&buf, n, blocks, threads).unwrap();
        assert_eq!(got_wide, want, "probe_sum_u32_wide mismatch for ({blocks}, {threads})");
    }
    probe.launch_empty().unwrap();
    dev.synchronize().unwrap();
    dev.free(buf).unwrap();
    assert_eq!(dev.live_buffers(), 0);
}
