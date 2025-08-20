struct Point5D {
  x: f32,
  y: f32,
  rgb: vec3<f32>,
}

fn gaussianKernal(distance: f32, bandwidth: f32) -> f32 {
  return exp(-(distance * distance) / (2 * (bandwidth * bandwidth)));
}

fn pointDistance(a: Point5D, b: Point5D) -> f32 {
  let dx = a.x - b.x;
  let dy = a.y - b.y;
  let dr = a.rgb.r - b.rgb.r;
  let dg = a.rgb.g - b.rgb.g;
  let db = a.rgb.b - b.rgb.b;
  // PrOGraMMiNg
  return sqrt(dx * dx + dy * dy + dr * dr + dg * dg + db * db);
}

// Can't just use textures because we need to handle changing x and y without changing location.
@group(0) @binding(0) var<storage> input_points: array<Point5D>;
@group(0) @binding(1) var<storage, read_write> shifted_points: array<Point5D>;
@group(0) @binding(2) var<uniform> bandwidth: f32;

@compute
@workgroup_size(1) // We want our invocation index to be reliable as an X * Y situation.
fn mean_shift(@builtin(workgroup_id) workgroup_id: vec3<u32>) {
  // Only support 2D invocations.
  let shift_index = workgroup_id.x * workgroup_id.y;
  var total_weight = 0.0;
  let input_point = input_points[shift_index];
  var shift_point = Point5D(0.0, 0.0, vec3<f32>(0.0, 0.0, 0.0));

  for (var current_point: u32 = 0; current_point < arrayLength(&input_points); current_point++) {
    // Get the current point.
    let compare_point = input_points[current_point];
    let distance = pointDistance(input_point, compare_point);
    let gaussian = gaussianKernal(distance, bandwidth); 
    shift_point.x += compare_point.x * gaussian;
    shift_point.y += compare_point.y * gaussian;
    shift_point.rgb += compare_point.rgb * gaussian;
    total_weight += gaussian;
  }

  shift_point.x /= total_weight;
  shift_point.y /= total_weight;
  shift_point.rgb /= total_weight;
  shifted_points[shift_index] = shift_point;
}

