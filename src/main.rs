mod mean_shift_gpu;

use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};
use rayon::{prelude::*, range};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

use crate::mean_shift_gpu::mean_shift_image;

#[derive(Debug, Clone, Copy)]
struct RGBPoint {
    x: f32,
    y: f32,
    r: f32,
    g: f32,
    b: f32,
}

impl RGBPoint {
    fn distance_squared(
        &self,
        other: &RGBPoint,
        spatial_bandwidth: f32,
        range_bandwidth: f32,
    ) -> f32 {
        let spatial_dist =
            ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)) / spatial_bandwidth.powi(2);
        let color_dist =
            ((self.r - other.r).powi(2) + (self.g - other.g).powi(2) + (self.b - other.b).powi(2))
                / range_bandwidth.powi(2);
        (spatial_dist + color_dist) / 2.0
    }
}

/// Spatial grid for efficient neighbor lookup
struct SpatialGrid {
    cells: HashMap<(i32, i32), Vec<usize>>,
    cell_size: f32,
}

impl SpatialGrid {
    fn new(points: &[RGBPoint], cell_size: f32) -> Self {
        let mut cells = HashMap::new();

        for (idx, point) in points.iter().enumerate() {
            let cell_x = (point.x / cell_size).floor() as i32;
            let cell_y = (point.y / cell_size).floor() as i32;
            cells
                .entry((cell_x, cell_y))
                .or_insert_with(Vec::new)
                .push(idx);
        }

        SpatialGrid { cells, cell_size }
    }

    fn get_neighbors(&self, point: &RGBPoint, radius: f32) -> Vec<usize> {
        let mut neighbors = Vec::new();
        let cell_radius = (radius / self.cell_size).ceil() as i32;
        let center_x = (point.x / self.cell_size).floor() as i32;
        let center_y = (point.y / self.cell_size).floor() as i32;

        for dx in -cell_radius..=cell_radius {
            for dy in -cell_radius..=cell_radius {
                if let Some(indices) = self.cells.get(&(center_x + dx, center_y + dy)) {
                    neighbors.extend_from_slice(indices);
                }
            }
        }

        neighbors
    }
}

pub struct MeanShift {
    spatial_bandwidth: f32,
    range_bandwidth: f32,
    convergence_threshold: f32,
    max_iterations: usize,
    subsample_factor: f32,
}

impl MeanShift {
    pub fn new(spatial_bandwidth: f32, range_bandwidth: f32) -> Self {
        MeanShift {
            spatial_bandwidth,
            range_bandwidth,
            convergence_threshold: 0.5,
            max_iterations: 20,
            subsample_factor: 0.1, // Process only 10% of pixels by default
        }
    }

    /// Gaussian kernel function
    #[inline]
    fn gaussian_kernel(&self, distance_squared: f32) -> f32 {
        (-1.0 / 2.0 * (distance_squared)).exp()
    }

    /// Fast mean shift using spatial grid and subsampling
    fn fast_mean_shift(&self, image: &RgbImage) -> Vec<usize> {
        let (width, height) = image.dimensions();
        let total_pixels = (width * height) as usize;

        println!("Converting image to points...");
        // Convert all pixels to points
        let all_points: Vec<RGBPoint> = (0..height)
            .into_par_iter()
            .flat_map(|y| {
                (0..width).into_par_iter().map(move |x| {
                    let pixel = image.get_pixel(x, y);
                    RGBPoint {
                        x: x as f32,
                        y: y as f32,
                        r: pixel[0] as f32,
                        g: pixel[1] as f32,
                        b: pixel[2] as f32,
                    }
                })
            })
            .collect();

        // Subsample points for processing
        let sample_size = ((total_pixels as f32) * self.subsample_factor).max(100.0) as usize;
        let step = (total_pixels / sample_size).max(1);

        println!(
            "Subsampling: processing {} of {} pixels ({}%)",
            sample_size,
            total_pixels,
            (self.subsample_factor * 100.0) as u32
        );

        let mut sample_indices: Vec<usize> = (0..total_pixels).step_by(step).collect();
        if sample_indices.len() > sample_size {
            sample_indices.truncate(sample_size);
        }

        // Create initial sample points
        let mut shifted_samples: Vec<RGBPoint> =
            sample_indices.iter().map(|&i| all_points[i]).collect();

        // Build spatial grid for efficient neighbor lookup
        println!("Building spatial index...");
        let grid = SpatialGrid::new(&all_points, self.spatial_bandwidth);
        let search_radius = self.spatial_bandwidth * 3.0;

        println!(
            "Performing mean shift on {} sample points...",
            sample_indices.len()
        );

        // Iterate until convergence (on sampled points only)
        for iteration in 0..self.max_iterations {
            let new_shifted: Vec<(RGBPoint, f32)> = shifted_samples
                .par_iter()
                .map(|point| {
                    // Get only nearby points using spatial grid
                    let neighbor_indices = grid.get_neighbors(point, search_radius);

                    let mut weighted_sum = RGBPoint {
                        x: 0.0,
                        y: 0.0,
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                    };
                    let mut weight_sum = 0.0;

                    for &idx in &neighbor_indices {
                        let other = &all_points[idx];
                        let dist_sq = point.distance_squared(
                            other,
                            self.spatial_bandwidth,
                            self.range_bandwidth,
                        );

                        if dist_sq < 9.0 {
                            let weight = self.gaussian_kernel(dist_sq);
                            weighted_sum.x += other.x * weight;
                            weighted_sum.y += other.y * weight;
                            weighted_sum.r += other.r * weight;
                            weighted_sum.g += other.g * weight;
                            weighted_sum.b += other.b * weight;
                            weight_sum += weight;
                        }
                    }

                    let new_point = if weight_sum > 0.0 {
                        RGBPoint {
                            x: weighted_sum.x / weight_sum,
                            y: weighted_sum.y / weight_sum,
                            r: weighted_sum.r / weight_sum,
                            g: weighted_sum.g / weight_sum,
                            b: weighted_sum.b / weight_sum,
                        }
                    } else {
                        *point
                    };

                    let shift = ((new_point.x - point.x).powi(2)
                        + (new_point.y - point.y).powi(2)
                        + (new_point.r - point.r).powi(2)
                        + (new_point.g - point.g).powi(2)
                        + (new_point.b - point.b).powi(2))
                    .sqrt();

                    (new_point, shift)
                })
                .collect();

            let total_shift: f32 = new_shifted.iter().map(|(_, s)| s).sum();
            let avg_shift = total_shift / shifted_samples.len() as f32;

            shifted_samples = new_shifted.into_iter().map(|(p, _)| p).collect();

            if iteration % 5 == 0 || avg_shift < self.convergence_threshold {
                println!("Iteration {}: avg shift = {:.4}", iteration, avg_shift);
            }

            if avg_shift < self.convergence_threshold {
                println!("Converged after {} iterations", iteration + 1);
                break;
            }
        }

        // Find unique colors from converged samples (ignore spatial position for mode detection)
        println!("Finding color modes from samples...");
        let mut color_modes: Vec<(f32, f32, f32)> = Vec::new();
        let color_merge_threshold = self.range_bandwidth * 1.5;

        for point in &shifted_samples {
            let mut found = false;
            for mode in &color_modes {
                let color_dist = ((point.r - mode.0).powi(2)
                    + (point.g - mode.1).powi(2)
                    + (point.b - mode.2).powi(2))
                .sqrt();
                if color_dist < color_merge_threshold {
                    found = true;
                    break;
                }
            }
            if !found {
                color_modes.push((point.r, point.g, point.b));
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
                    let color_dist = (point.r - mode.0).powi(2)
                        + (point.g - mode.1).powi(2)
                        + (point.b - mode.2).powi(2);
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

    /// Alternative: Use only color quantization (very fast, less accurate)
    fn color_quantization_fallback(&self, image: &RgbImage) -> Vec<usize> {
        let (width, height) = image.dimensions();
        let num_bins = (256.0 / self.range_bandwidth).round() as usize;

        println!(
            "Using fast color quantization with {} bins per channel",
            num_bins
        );

        let labels: Vec<usize> = (0..height)
            .into_par_iter()
            .flat_map(|y| {
                (0..width).into_par_iter().map(move |x| {
                    let pixel = image.get_pixel(x, y);
                    let r_bin = (pixel[0] as usize * num_bins / 256).min(num_bins - 1);
                    let g_bin = (pixel[1] as usize * num_bins / 256).min(num_bins - 1);
                    let b_bin = (pixel[2] as usize * num_bins / 256).min(num_bins - 1);
                    r_bin * num_bins * num_bins + g_bin * num_bins + b_bin
                })
            })
            .collect();

        // Remap to consecutive labels
        let unique_labels: std::collections::HashSet<usize> = labels.iter().cloned().collect();
        let mut label_map = HashMap::new();
        for (new_label, old_label) in unique_labels.iter().enumerate() {
            label_map.insert(*old_label, new_label);
        }

        let remapped: Vec<usize> = labels.iter().map(|&l| label_map[&l]).collect();
        println!(
            "Quantization complete: {} unique colors",
            unique_labels.len()
        );

        remapped
    }

    pub fn with_subsample_factor(mut self, factor: f32) -> Self {
        self.subsample_factor = factor.clamp(0.01, 1.0);
        self
    }

    pub fn with_convergence_threshold(mut self, threshold: f32) -> Self {
        self.convergence_threshold = threshold;
        self
    }

    pub fn with_max_iterations(mut self, max_iter: usize) -> Self {
        self.max_iterations = max_iter;
        self
    }
}

/// Generate distinct bright colors for visualization
fn generate_bright_colors(n: usize) -> Vec<[u8; 3]> {
    let mut colors = Vec::with_capacity(n);

    // Predefined bright colors for better visibility
    let bright_palette = [
        [255, 0, 0],   // Red
        [0, 255, 0],   // Green
        [0, 0, 255],   // Blue
        [255, 255, 0], // Yellow
        [255, 0, 255], // Magenta
        [0, 255, 255], // Cyan
        [255, 128, 0], // Orange
        [128, 0, 255], // Purple
        [0, 255, 128], // Spring Green
        [255, 0, 128], // Rose
        [128, 255, 0], // Lime
        [0, 128, 255], // Sky Blue
    ];

    for i in 0..n {
        if i < bright_palette.len() {
            colors.push(bright_palette[i]);
        } else {
            // Generate using golden ratio for good distribution
            let golden_ratio = 0.618033988749895;
            let hue = (i as f32 * golden_ratio * 360.0) % 360.0;

            let c = 1.0;
            let x = c * (1.0 - ((hue / 60.0) % 2.0 - 1.0).abs());

            let (r, g, b) = match hue as u32 {
                0..=59 => (c, x, 0.0),
                60..=119 => (x, c, 0.0),
                120..=179 => (0.0, c, x),
                180..=239 => (0.0, x, c),
                240..=299 => (x, 0.0, c),
                _ => (c, 0.0, x),
            };

            colors.push([(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]);
        }
    }

    colors
}

/// Process an image file with optimized mean shift
pub async fn process_image(
    input_path: &str,
    output_path: &str,
    mut spatial_bandwidth: f32,
    mut range_bandwidth: f32,
    fast_mode: bool,
) -> Result<(), Box<dyn Error>> {
    println!("Loading image: {}", input_path);
    let img = image::open(input_path)?;
    let rgb_img = img.to_rgb8();
    let (width, height) = rgb_img.dimensions();

    println!("Image dimensions: {}x{}", width, height);
    let total_pixels = width * height;

    // Scale bandwidth parameters based on image size for better results
    let size_factor = ((width * height) as f32 / 100_000.0).sqrt().max(1.0);
    spatial_bandwidth *= size_factor;
    range_bandwidth = range_bandwidth.max(20.0); // Ensure minimum color bandwidth

    println!(
        "Adjusted parameters: spatial={:.1}, range={:.1}",
        spatial_bandwidth, range_bandwidth
    );

    let start = std::time::Instant::now();

    let labels = { mean_shift_image(rgb_img, range_bandwidth, 30).await };

    let duration = start.elapsed();
    println!(
        "Clustering completed in {:.2} seconds",
        duration.as_secs_f32()
    );

    // Find number of unique clusters
    let max_label = *labels.iter().max().unwrap_or(&0);
    let num_clusters = max_label + 1;

    // Generate colors
    let colors = generate_bright_colors(num_clusters);

    // Create output image
    println!("Creating segmented image...");
    let mut output_img = RgbImage::new(width, height);

    // Parallel pixel coloring
    let pixels: Vec<(u32, u32, [u8; 3])> = (0..height)
        .into_par_iter()
        .flat_map(|y| {
            (0..width).into_par_iter().map({
                let colors = &colors;
                let labels = &labels;
                move |x| {
                    let idx = (y * width + x) as usize;
                    (x, y, colors[labels[idx]])
                }
            })
        })
        .collect();

    for (x, y, color) in pixels {
        output_img.put_pixel(x, y, Rgb(color));
    }

    println!("Saving segmented image: {}", output_path);
    output_img.save(output_path)?;

    println!(
        "Successfully processed image with {} segments",
        num_clusters
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 3 {
        println!(
            "Usage: {} <input_image> <output_image> [spatial_bandwidth] [range_bandwidth] [--fast]",
            args[0]
        );
        println!("Example: {} input.jpg output.png 20 40", args[0]);
        println!("         {} input.jpg output.png 20 40 --fast", args[0]);
        println!("\nRecommended values:");
        println!("  - Natural photos: spatial=20-50, range=30-50");
        println!("  - Simple graphics: spatial=10-20, range=20-30");
        println!("  - Default: spatial=20, range=40");
        println!("\nUse --fast flag for very large images (uses color quantization)");
        return Ok(());
    }

    let input_path = &args[1];
    let output_path = &args[2];

    let spatial_bandwidth = if args.len() > 3 && args[3] != "--fast" {
        args[3].parse().unwrap_or(20.0)
    } else {
        20.0 // Increased default
    };

    let range_bandwidth = if args.len() > 4 && args[4] != "--fast" {
        args[4].parse().unwrap_or(40.0)
    } else {
        40.0 // Increased default
    };

    let fast_mode = args.iter().any(|arg| arg == "--fast");

    println!(
        "Base parameters: spatial={}, range={}, fast_mode={}",
        spatial_bandwidth, range_bandwidth, fast_mode
    );

    let input_path = input_path.to_string();
    let output_path = output_path.to_string();
    let join_handle = tokio::spawn(async move {
        let input_path = &input_path;
        let output_path = &output_path;
        process_image(
            input_path,
            output_path,
            spatial_bandwidth,
            range_bandwidth,
            fast_mode,
        )
        .await;
    });

    join_handle.await?;

    Ok(())
}
