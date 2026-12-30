use anyhow::{ensure, Result};
use image::{Rgb, RgbImage};
use serde::Serialize;

pub struct Letterbox {
    size: usize,
    width: u32,
    height: u32,
    scale: f32,
    left: u32,
    top: u32,
}
impl Letterbox {
    pub fn prepare(img: &RgbImage, size: usize) -> (Self, Vec<f32>) {
        let (width, height) = img.dimensions();
        let scale = size as f32 / width.max(height) as f32;
        let w = (width as f32 * scale).round_ties_even().max(1.) as u32;
        let h = (height as f32 * scale).round_ties_even().max(1.) as u32;
        let left = (size as u32 - w) / 2;
        let top = (size as u32 - h) / 2;
        let mut data = vec![114. / 255.; 3 * size * size];
        // Interpolate at half-pixel centers, packing directly into the NCHW planes.
        let axis = |dst: u32, src: u32| {
            (0..dst)
                .map(|v| {
                    let pos = ((v as f64 + 0.5) * src as f64 / dst as f64 - 0.5)
                        .clamp(0., (src - 1) as f64);
                    let lo = pos as u32;
                    (lo, (lo + 1).min(src - 1), (pos - lo as f64) as f32)
                })
                .collect::<Vec<_>>()
        };
        let xs = axis(w, width);
        for (y, (y0, y1, dy)) in axis(h, height).into_iter().enumerate() {
            for (x, &(x0, x1, dx)) in xs.iter().enumerate() {
                let i = (y + top as usize) * size + x + left as usize;
                let a = img.get_pixel(x0, y0);
                let b = img.get_pixel(x1, y0);
                let c = img.get_pixel(x0, y1);
                let d = img.get_pixel(x1, y1);
                for k in 0..3 {
                    let u = a[k] as f32 * (1. - dx) + b[k] as f32 * dx;
                    let v = c[k] as f32 * (1. - dx) + d[k] as f32 * dx;
                    data[i + k * size * size] = (u * (1. - dy) + v * dy).round() / 255.;
                }
            }
        }
        (
            Self {
                size,
                width,
                height,
                scale,
                left,
                top,
            },
            data,
        )
    }
    fn restore(&self, mut b: [f32; 4]) -> [f32; 4] {
        for i in [0, 2] {
            b[i] = ((b[i] - self.left as f32) / self.scale).clamp(0., self.width as f32);
            b[i + 1] = ((b[i + 1] - self.top as f32) / self.scale).clamp(0., self.height as f32);
        }
        b
    }
}

#[derive(Serialize, Debug)]
pub struct Detection {
    class_id: usize,
    confidence: f32,
    xyxy: [f32; 4],
    #[serde(skip)]
    index: usize,
}

fn overlap(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |s: [f32; 4]| (s[2] - s[0]) * (s[3] - s[1]);
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    intersection / (area(a) + area(b) - intersection + 1e-7)
}

pub struct Head<'a> {
    pub dims: &'a [i64],
    pub data: &'a [f32],
    pub proto: Option<(&'a [i64], &'a [f32])>,
    pub classes: usize,
}
impl Head<'_> {
    pub fn decode(
        &self,
        lb: &Letterbox,
        conf: f32,
        mut canvas: Option<&mut RgbImage>,
    ) -> Result<Vec<Detection>> {
        let masks = match self.proto {
            Some(([1, c, h, w], v))
                if *c > 0 && *w > 0 && *h > 0 && v.iter().all(|x| x.is_finite()) =>
            {
                *c as usize
            }
            None => 0,
            _ => anyhow::bail!("invalid segmentation prototype"),
        };
        ensure!(
            self.data.iter().all(|x| x.is_finite()),
            "non-finite prediction"
        );
        ensure!(
            matches!(self.dims, [1, a, b] if *a > 0 && *b > 0),
            "expected [1,C,N] or [1,N,C]"
        );
        let (a, b) = (self.dims[1] as usize, self.dims[2] as usize);
        let raw = a == 4 + self.classes + masks;
        let end = b == 6 + masks;
        ensure!(
            raw != end,
            "unsupported or ambiguous YOLO head {:?}",
            self.dims
        );
        let at = |i: usize, c: usize| {
            if raw {
                self.data[c * b + i]
            } else {
                self.data[i * b + c]
            }
        };
        let mut candidates = Vec::new();
        for i in 0..if raw { b } else { a } {
            let (class_id, confidence, xyxy) = if raw {
                let mut cls = 0;
                for k in 1..self.classes {
                    if at(i, 4 + k) > at(i, 4 + cls) {
                        cls = k
                    }
                }
                let (x, y, w, h) = (at(i, 0), at(i, 1), at(i, 2) * 0.5, at(i, 3) * 0.5);
                (cls, at(i, 4 + cls), [x - w, y - h, x + w, y + h])
            } else {
                let k = at(i, 5);
                ensure!(
                    k >= 0. && k.fract() == 0. && k < self.classes as f32,
                    "invalid class"
                );
                (
                    k as usize,
                    at(i, 4),
                    [at(i, 0), at(i, 1), at(i, 2), at(i, 3)],
                )
            };
            if confidence > conf && xyxy[2] > xyxy[0] && xyxy[3] > xyxy[1] {
                candidates.push(Detection {
                    class_id,
                    confidence,
                    xyxy,
                    index: i,
                });
            }
        }
        candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        let mut kept: Vec<Detection> = Vec::new();
        for d in candidates.into_iter().take(30000) {
            if raw
                && kept
                    .iter()
                    .any(|k| k.class_id == d.class_id && overlap(k.xyxy, d.xyxy) > 0.7)
            {
                continue;
            }
            kept.push(d);
            if kept.len() == 300 {
                break;
            }
        }
        for det in &mut kept {
            let [x1, y1, x2, y2] = lb.restore(det.xyxy);
            det.xyxy = [x1, y1, x2, y2];
            if let Some(img) = canvas.as_deref_mut() {
                let (left, top, right, bottom) =
                    (x1 as u32, y1 as u32, x2.ceil() as u32, y2.ceil() as u32);
                if right <= left || bottom <= top {
                    continue;
                }
                // Reconstruct only the part of the prototype covered by this instance.
                if let Some((shape, proto)) = self.proto {
                    let (h, w) = (shape[2] as usize, shape[3] as usize);
                    let coeff = if raw { 4 + self.classes } else { 6 };
                    let mut mask = vec![0.; w * h];
                    for c in 0..masks {
                        let value = at(det.index, coeff + c);
                        for (j, v) in mask.iter_mut().enumerate() {
                            *v += value * proto[c * w * h + j]
                        }
                    }
                    let map = |v: u32, offset: u32, n: usize| {
                        ((((v as f32 + 0.5) * lb.scale + offset as f32) * n as f32 / lb.size as f32)
                            as usize)
                            .min(n - 1)
                    };
                    for y in top..bottom {
                        let row = map(y, lb.top, h) * w;
                        for x in left..right {
                            if mask[row + map(x, lb.left, w)] > 0. {
                                let p = img.get_pixel_mut(x, y);
                                *p = Rgb([p[0] / 2, p[1] / 2 + 110, p[2] / 2 + 80]);
                            }
                        }
                    }
                }
                let color = Rgb([20, 240, 165]);
                for x in left..right {
                    img.put_pixel(x, top, color);
                    img.put_pixel(x, bottom - 1, color);
                }
                for y in top..bottom {
                    img.put_pixel(left, y, color);
                    img.put_pixel(right - 1, y, color);
                }
            }
        }
        kept.retain(|d| d.xyxy[2] > d.xyxy[0] && d.xyxy[3] > d.xyxy[1]);
        Ok(kept)
    }
}

#[test]
fn nms_and_letterbox() {
    let (lb, _) = Letterbox::prepare(&RgbImage::new(100, 50), 100);
    let head = Head {
        dims: &[1, 6, 3],
        data: &[
            50., 50., 50., 50., 50., 50., 20., 20., 20., 20., 20., 20., 0.9, 0.8, 0., 0., 0., 0.95,
        ],
        proto: None,
        classes: 2,
    };
    let items = head.decode(&lb, 0.3, None).unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].class_id, 1);
    assert_eq!(items[0].xyxy, [40., 15., 60., 35.]);
}

#[test]
fn end_to_end_segment() {
    let mut img = RgbImage::new(8, 8);
    let (lb, _) = Letterbox::prepare(&img, 8);
    let head = Head {
        dims: &[1, 1, 7],
        data: &[1., 1., 7., 7., 0.8, 0., 1.],
        proto: Some((&[1, 1, 2, 2], &[1., -1., 1., -1.])),
        classes: 1,
    };
    let items = head.decode(&lb, 0.3, Some(&mut img)).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(img.get_pixel(2, 3)[1], 110);
    assert_eq!(img.get_pixel(5, 3)[1], 0);
    assert_eq!(img.get_pixel(0, 0)[1], 0);
}
