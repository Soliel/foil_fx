use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgb, RgbImage};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use tokio::time;
use wgpu::{PollStatus, util::DeviceExt};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Point5D {
    x: f32,
    y: f32,
    rgb: [f32; 3],
}

pub async fn mean_shift_image(
    image: ImageBuffer<Rgb<u8>, Vec<u8>>,
    bandwidth: f32,
    num_iterations: u32,
) -> Vec<usize> {
    let (width, height) = image.dimensions();
    let rgb_image: &RgbImage = &image;

    let all_points: Vec<Point5D> = (0..height)
        .into_par_iter()
        .flat_map(|y| {
            (0..width).into_par_iter().map(move |x| {
                let pixel = rgb_image.get_pixel(x, y);
                Point5D {
                    x: x as f32,
                    y: y as f32,
                    rgb: [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32],
                }
            })
        })
        .collect();

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        ..Default::default()
    });

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .unwrap();

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: wgpu::Trace::Off,
        })
        .await
        .unwrap();

    device.on_uncaptured_error(Box::new(|error| {
        println!("Uncaptured error: {:?}", error);
    }));

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Mean Shift Shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mean_shift_compute.wgsl").into()),
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Mean Shift Pipeline"),
        layout: None,
        module: &shader,
        entry_point: None,
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    });

    let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Input Buffer"),
        contents: bytemuck::cast_slice(&all_points),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        size: (all_points.len() * std::mem::size_of::<Point5D>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bandwidth_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Bandwidth Buffer"),
        contents: bytemuck::bytes_of(&bandwidth),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Mean Shift Bind Group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bandwidth_buffer.as_entire_binding(),
            },
        ],
    });

    for _ in 0..num_iterations {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Mean Shift Command Encoder"),
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Mean Shift Compute Pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(width, height, 1);
        }

        encoder.copy_buffer_to_buffer(
            &output_buffer,
            0,
            &input_buffer,
            0,
            output_buffer.size() as u64,
        );

        queue.submit(Some(encoder.finish()));
        loop {
            time::sleep(std::time::Duration::from_millis(100)).await;
            let result = device.poll(wgpu::PollType::Poll);
            if let Ok(PollStatus::QueueEmpty) = result {
                break;
            }
        }
    }

    let buffer_slice = output_buffer.slice(..);
    buffer_slice.map_async(wgpu::MapMode::Read, |result| {
        if let Err(e) = result {
            eprintln!("Failed to map buffer: {:?}", e);
        }
    });

    let _ = device.poll(wgpu::PollType::Wait);

    let output_data = buffer_slice.get_mapped_range();

    let output_points: Vec<Point5D> = bytemuck::cast_slice(&output_data).to_vec();

    // Now we have pixel data in `output_buffer`
    println!("Finding color modes from samples...");
    let mut color_modes: Vec<(f32, f32, f32)> = Vec::new();
    let color_merge_threshold = bandwidth * 1.5;

    for point in &output_points {
        let mut found = false;
        for mode in &color_modes {
            let color_dist = ((point.rgb[0] - mode.0).powi(2)
                + (point.rgb[1] - mode.1).powi(2)
                + (point.rgb[2] - mode.2).powi(2))
            .sqrt();
            if color_dist < color_merge_threshold {
                found = true;
                break;
            }
        }
        if !found {
            color_modes.push((point.rgb[0], point.rgb[1], point.rgb[2]));
        }
    }

    println!(
        "Found {} color modes, assigning all pixels...",
        color_modes.len()
    );

    // Assign all pixels to nearest color mode (ignoring spatial distance for assignment)
    let labels: Vec<usize> = all_points
        .par_iter()
        .map(|point| {
            let mut best_mode = 0;
            let mut best_color_dist = f32::MAX;

            for (mode_idx, mode) in color_modes.iter().enumerate() {
                let color_dist = (point.rgb[0] - mode.0).powi(2)
                    + (point.rgb[1] - mode.1).powi(2)
                    + (point.rgb[2] - mode.2).powi(2);
                if color_dist < best_color_dist {
                    best_color_dist = color_dist;
                    best_mode = mode_idx;
                }
            }
            best_mode
        })
        .collect();

    labels
}
