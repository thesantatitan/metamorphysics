"""Headless ModernGL camera rig for the OpenArm workcell twin.

Each camera is rendered as the cube faces its lens covers and then resampled along the measured
per-pixel rays of the Dec 9 calibration (``plumb_bob`` waist / chest cameras, ``equidistant`` wrist
cameras), so simulated images share the real cameras' distortion. A second shader pass writes metric
depth and per-pixel segmentation ids (workcell / robot / bottle body / cap) for the same pixels.

Geometry comes from the phone-video reconstruction ``visual.npz`` (vertices grouped by rigid link) and
the ``worktop.png`` paper texture; poses come from any ``{link name: 4x4 world transform}`` mapping,
with bottle and cap poses supplied separately by ``render_quartet``.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import moderngl
import numpy as np

from .visual_assets import (
    BODY_CENTER_M,
    POLICY_CAMERAS,
    REPO_ROOT,
    AssetBundle,
    load_asset_bundle,
    pixel_rays,
)

DEFAULT_VISUAL_PROFILE = REPO_ROOT / "configs/visual_profile.npz"
if not DEFAULT_VISUAL_PROFILE.is_file():  # Installed wheel.
    DEFAULT_VISUAL_PROFILE = Path(sys.prefix) / "share/openarm-mmp/visual_profile.npz"
OVERVIEW = "overview"
SEG_BACKGROUND = 0
SEG_WORKCELL = 1
SEG_ROBOT = 2
SEG_BOTTLE = 3
SEG_CAP = 4
SEGMENTATION_IDS = {
    "background": SEG_BACKGROUND,
    "workcell": SEG_WORKCELL,
    "robot": SEG_ROBOT,
    "bottle": SEG_BOTTLE,
    "cap": SEG_CAP,
}
LIGHT_POSITION = (0.42, 0.34, 1.97)
OVERVIEW_EYE = (0.68, -0.21, 0.90)
OVERVIEW_TARGET = (0.22, 0.0, 0.47)
OVERVIEW_FOCAL_PX = 415.0
_MAX_GROUPS = 48
_NEAR_M = 0.002

_VERTEX = """#version 330
in vec3 p, n, col; in float metal, rough, tag, group_id; in vec2 texcoord;
uniform mat4 bones[48], vp;
uniform float segment[48]; flat out int part;
out vec3 world, normal, color, tangent; out vec2 uv; out vec3 surface;
void main() {
  part = int(segment[int(group_id)]); mat4 t = bones[int(group_id)]; world = (t * vec4(p, 1)).xyz; normal = mat3(t) * n;
  tangent = mat3(t) * vec3(-p.y, p.x, 0.);
  gl_Position = vp * vec4(world, 1); color = col; surface = vec3(metal, rough, tag);
  uv = tag == 4. ? vec2(p.z, length(p.xy)) : texcoord;
}"""
_ROOM = """
uniform sampler2DArray room;
// Sample the same world-space box projection used to accumulate the training texture.
// The underlying geometry supplies parallax and depth, including table/wall discontinuities.
vec4 roomColor(vec3 d) {
  vec3 a = abs(d);
  int axis = (a.x >= a.y && a.x >= a.z) ? 0 : ((a.y >= a.z) ? 1 : 2);
  vec2 st = (axis == 0) ? d.yz : ((axis == 1) ? d.xz : d.xy);
  float layer = float(2 * axis + int(d[axis] < 0.));
  return texture(room, vec3(.5 + .5 * st / a[axis], layer));
}
// Leave highlight headroom for metering, retaining the tint of the paper.
vec3 rolloff(vec3 rgb) {
  float peak = max(rgb.r, max(rgb.g, rgb.b));
  return rgb * (1. - .010 * smoothstep(.86, 1., peak));
}
"""
_FRAGMENT = (
    """#version 330
in vec3 world, normal, color, tangent, surface; in vec2 uv; out vec4 pixel;
uniform sampler2D paper, shadow, penumbra; uniform mat4 lamp; uniform vec3 eye, light_pos;
flat in int part;
uniform int mode;  // 0 legacy, 1 fixed plate, 2 wrist, 3 overview
uniform sampler2D tone;
uniform vec3 room_center, cap_side, cap_top, glass_white, optical, bottle_base;
uniform float shadow_strength, vignette, table_z;

"""
    + _ROOM
    + """
vec3 response(vec3 rgb) {
  vec3 st = (rgb * 255. + .5) / 256.;
  return vec3(texture(tone, vec2(st.r,.5)).r, texture(tone, vec2(st.g,.5)).g,
              texture(tone, vec2(st.b,.5)).b);
}
vec3 capColor(vec3 N, vec3 V, vec3 light, float shade, float relief) {
  float valley = .5 - .5 * cos(6.2831853 * uv.x);
  vec3 key = normalize(vec3(-.7, -.65, .32));
  vec3 fill = normalize(vec3(.45, .85, .25));
  float ceiling = max(dot(N, light), 0.);
  float side = .38 * max(dot(N, key), 0.) + .24 * max(dot(N, fill), 0.);
  vec3 blue = mix(cap_side, cap_top, min(1., ceiling + side)) * (.74 + .26 * shade);
  float fresnel = .04 + .96 * pow(1. - clamp(dot(N,V), 0., 1.), 5.);
  float gloss = .09 * pow(max(dot(N, normalize(light + V)), 0.), 32.)
              + .19 * pow(max(dot(N, normalize(key + V)), 0.), 19.)
              + .12 * pow(max(dot(N, normalize(fill + V)), 0.), 19.);
  float cavity = 1. + relief * (.12 - .37 * valley);
  // The molded lid has a shallow raised lip and a central gate mark.
  float radius = length(tangent);
  float lip = 1. - smoothstep(.00015, .00065, abs(radius - .023));
  float gate = 1. - smoothstep(.0006, .0013, radius);
  float lid = smoothstep(.95, 1., ceiling) * (.045 * lip + .08 * gate);
  return cavity * (blue + shade * gloss + .12 * fresnel + lid);
}
// Project coverage, rather than depth, through a broad overhead source.
// These two mip levels have roughly 9 and 18 mm footprints on the worktop.
float paperShadow(vec2 st) {
  float soft = textureLod(penumbra, st, 2.5).r;
  float sharp = textureLod(penumbra, st, 1.35).r;
  float dz = abs(bottle_base.z - table_z);
  float r = length(world.xy - bottle_base.xy);
  float base = 1. - smoothstep(.025, .034 + dz, r);
  float rim = 1. - smoothstep(.001, .005 + dz, abs(r - .026));
  float contact = (.72 * base + .50 * rim) * exp(-dz * 75.);
  return max(.90 * mix(soft, sharp, .52), contact);
}
vec4 glassColor(vec3 N, vec3 V, float spec) {
  // Approximate the first interface of clear borosilicate (n=1.47).
  // Subsequent interfaces blend over the actual underlying color.
  float facing = clamp(dot(N,V), 0., 1.);
  float fresnel = .036 + .964 * pow(1. - facing, 5.);
  vec3 R = reflect(-V,N), T = refract(-V,N,1./1.47);
  float strip = pow(max(0., 1. - abs(R.y - .24)), 19.)
              + .55 * pow(max(0., 1. - abs(R.x + .42)), 26.);
  float lamp = pow(abs(R.z), 28.);
  float highlight = min(1., .78 * strip + .67 * lamp + spec);
  // The curved foot and shoulder pick up the bench below the dark wall.
  float bench = smoothstep(.02, .42, -T.z);
  vec3 through = mix(vec3(.24,.25,.29), glass_white, bench);
  float curve = smoothstep(.12, .68, abs(N.z));
  float contour = 1. - smoothstep(.10, .48, facing);
  vec3 edge = mix(vec3(.15,.22,.25), glass_white, fresnel);
  vec3 rgb = mix(through, edge, contour);
  // Thickness at the heel and rolled shoulder catches small caustics.
  float heel = 1. - smoothstep(-.032, -.026, uv.x);
  float shoulder = smoothstep(.025, .033, uv.x) * (1. - smoothstep(.040, .045, uv.x));
  float thick = max(heel, shoulder);
  rgb = mix(rgb, vec3(.24,.30,.33), .42 * thick);
  highlight = min(1., highlight + thick * (.14 + .45 * lamp));
  float alpha = .065 + .22 * curve + .42 * contour + .20 * fresnel + .17 * thick;
  return vec4(mix(rgb, glass_white, highlight), mix(alpha, .9, highlight));
}
vec3 robotColor(vec3 N, vec3 V, float diffuse, float spec, float shade) {
  float rim = pow(1. - clamp(dot(N,V),0.,1.), 3.);
  float bounce = max(0.,-N.z);
  float key = diffuse * shade;
  vec3 R = reflect(-V,N);
  float panel = pow(max(0., R.z), 12.);
  bool matte = surface.x < .05 && surface.y > .5;
  bool anodized = surface.z > 4.5;
  vec3 rgb;
  if (color.r < .05) {
    // Do not map black TPU highlights through the bright arm-shell
    // quantiles. Use the sensor black level, then add material-specific light.
    vec3 black = mode == 3 ? vec3(.18,.18,.2) : response(vec3(.067));
    black = mix(black, vec3(black.g), .6);
    if (mode == 2) black *= vec3(1.07,1.05,1.23);
    if (anodized) {
      // The jaw carriage and camera housing share one black-anodized mesh.
      rgb = black * (.83 + .42 * key + .12 * bounce);
      rgb += .29 * spec + .14 * rim + .14 * panel;
    } else if (matte) {
      rgb = black * (.83 + .59 * key + .12 * bounce);
      rgb += .10 * spec + .22 * rim + .05 * panel;
    } else {
      rgb = black * (.66 + .35 * key + .12 * bounce);
      rgb += (.06 + .19 * surface.x) * (spec + .38 * panel) + .11 * rim;
    }
  } else {
    vec3 linear = color * (.34 + .60 * key + .17 * bounce);
    vec3 shell = pow(linear, vec3(1./2.2));
    rgb = mode == 3 ? shell : mix(shell, response(shell), mode == 1 ? .78 : .35);
    rgb += (.055 + .15 * surface.x) * (.65 * spec + .35 * panel) + .05 * rim;
  }
  float axis = dot(V, optical);
  rgb *= exp(vignette * (1. - axis * axis));
  // The fixed cameras have a measured black pedestal around 50/255,
  // even out at the edges of the image. Roll into it below midtones.
  if (mode == 1) {
    vec3 pedestal = vec3(.222,.220,.227);
    rgb += .78 * max(pedestal - rgb, vec3(0.));
  }
  return rgb;
}
void main() {
  vec3 light = normalize(light_pos - world);
  vec3 N = normalize(normal), V = normalize(eye - world); if (dot(N, V) < 0.) N = -N;
  // Cap UVs carry continuous flute cycles and relief amplitude. Measure the footprint
  // before branching so derivatives remain valid at silhouettes and occlusions.
  float frequency = length(vec2(dFdx(uv.x), dFdy(uv.x)));
  float relief = uv.y * (1. - smoothstep(.22, .57, frequency));
  if (part == 4 && relief > 0.) {
    // Slope of the 0.9 mm peak-to-trough sinusoid on a 26.55 mm radius.
    N = normalize(N + .712 * relief * sin(6.2831853 * uv.x) * normalize(tangent));
  }
  vec3 h = normalize(light + V); vec3 c = color;
  int tag = int(surface.z + .5);
  if (tag == 1) c = pow(texture(paper, uv).rgb, vec3(2.2));
  if (tag == 2) c *= .83 + .11 * sin(150. * world.y + 3. * sin(22. * world.x)) + .05 * sin(350. * world.y);
  if (tag == 3) { vec2 tile = abs(fract(world.xy / .41) - .5);
    c *= mix(.97, .42, smoothstep(.49, .5, max(tile.x, tile.y))); }
  vec3 proj = (lamp * vec4(world, 1)).xyz * .5 + .5; float shade = 1.;
  bool inside = all(greaterThan(proj, vec3(0.))) && all(lessThan(proj, vec3(1.)));
  if (mode != 0 && part == 1) {
    float occlusion = tag == 1 && inside ? paperShadow(proj.xy) : 0.;
    float attenuation = 1. - shadow_strength * occlusion;
    // Preserve a little of the measured paper texture in saturated plate areas.
    if (tag == 1 && mode != 3) attenuation *= 1. - .055 * max(0., .76 - c.g);
    // In the fixed view alpha stores foreground coverage including the shadow.
    if (mode == 1) { pixel = vec4(0., 0., 0., 1. - attenuation); return; }
    vec3 base = pow(c, vec3(1./2.2));
    if (mode == 2) {
      vec4 plate = roomColor(world - room_center);
      base = mix(base, plate.rgb, plate.a);
    } else {
      // Uncalibrated overview keeps the reconstructed walls and paper UVs.
      float sky = .5 + .5 * N.z;
      float pool = 1. / (1. + dot(world.xy, world.xy));
      base *= .67 + .12 * sky + .21 * pool;
      if (tag == 0 && color.r > .4 && surface.x < .2) {
        // Indirect light above the worktop and a warmer falloff at floor level.
        base *= vec3(1.12,1.09,1.02) * (.92 + .43 * smoothstep(-.8,1.7,world.z));
      }
      if (tag == 1) base = mix(base, vec3(.94,.94,.93), .32);
    }
    pixel = vec4(rolloff(base) * attenuation, 1.);
    return;
  }
  if (inside) {
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
      shade -= .075 * float(texture(shadow, proj.xy + vec2(i, j) / 768.).r < proj.z - .0014);
  }
  float diffuse = max(dot(N, light), 0.);
  float spec = pow(max(dot(N, h), 0.), mix(100., 9., surface.y));
  vec3 lin = c * (.42 + .9 * diffuse * shade) + shade * spec * mix(.10, .5, surface.x);
  if (mode != 0) {
    if (tag == 4) {
      pixel = glassColor(N, V, spec);
    } else if (part == 4) {
      pixel = vec4(capColor(N, V, light, shade, relief), 1.);
    } else if (part == 3) {
      vec3 blue = mix(cap_side, cap_top, (.32 + .68 * diffuse) * shade);
      float rim = pow(1. - clamp(dot(N,V), 0., 1.), 3.);
      pixel = vec4(blue + .15 * spec + .10 * rim, 1.);
    } else {
      pixel = vec4(robotColor(N, V, diffuse, spec, shade), 1.);
    }
    return;
  }
  if (tag == 4) { float f = pow(1. - abs(dot(N, V)), 3.);
    lin = mix(vec3(.35, .42, .43), vec3(.9, .95, 1.), f) + spec;
    pixel = vec4(pow(clamp(lin, 0., 1.), vec3(1. / 2.2)), .12 + .55 * f); }
  else pixel = vec4(pow(clamp(lin, 0., 1.), vec3(1. / 2.2)), 1.);
}"""
)
# Resolve the lens on the GPU so readback costs one policy image, not five cube faces.
_RESOLVE_VERTEX = """#version 330
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
  gl_Position = vec4(p, 0., 1.);
}"""
_RESOLVE_FRAGMENT = (
    """#version 330
uniform sampler2D atlas, lens, plate, scene_depth;
uniform bool fixed_view;
uniform mat3 rotation;
out vec4 pixel;
"""
    + _ROOM
    + """
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 st = texelFetch(lens, p, 0).xy;
  vec4 fg = texture(atlas, st);
  // Zero-alpha wrist rays missed the room mesh. Use the same directions
  // as the far-field training samples, including partial glass coverage.
  vec3 bg = texelFetch(plate, p, 0).rgb;
  float defocus = 0.;
  if (!fixed_view) {
    // The wrist plate stores unit rays. Undo the cube-face projection
    // to get inverse distance, including the off-axis fisheye periphery.
    vec3 a = abs(bg);
    float invRange = (1.0002 - texture(scene_depth, st).r) * 500. * max(a.x, max(a.y,a.z));
    // Thin-lens near-focus approximation. Preserve detail beyond 55 mm.
    defocus = clamp((invRange - 1./.055) * .018, 0., 1.);
    if (fg.a < 1.) bg = roomColor(rotation * bg).rgb;
  }
  pixel = vec4(fg.rgb + (1. - fg.a) * rolloff(bg), defocus);
}"""
)
_SAMPLE_FRAGMENT = """#version 330
uniform sampler2D atlas, lens;
uniform bool nearest;
out vec4 pixel;
void main() {
  vec4 uv = texelFetch(lens, ivec2(gl_FragCoord.xy), 0);
  pixel = nearest ? texelFetch(atlas, ivec2(uv.zw), 0) : texture(atlas, uv.xy);
}"""
_SENSOR_FRAGMENT = """#version 330
uniform sampler2D image;
uniform vec3 gain;
uniform vec2 bandwidth;
uniform float radius;
out vec4 pixel;
void main() {
  vec2 stepUV = 1. / vec2(textureSize(image, 0));
  vec2 p = gl_FragCoord.xy * stepUV;
  vec2 d = stepUV * radius;
  vec4 sampleColor = texture(image, p);
  vec3 rgb = sampleColor.rgb;
  // Four bilinear taps give a separable low-pass kernel. The native
  // 4:2:0 sensor has less chroma bandwidth than luma at the policy grid.
  vec3 blurred = .25 * (texture(image, p + d).rgb + texture(image, p - d).rgb
                      + texture(image, p + vec2(d.x,-d.y)).rgb
                      + texture(image, p - vec2(d.x,-d.y)).rgb);
  vec3 delta = blurred - rgb;
  float luma = dot(delta, vec3(.299,.587,.114));
  vec3 filtered = rgb + bandwidth.x * luma + bandwidth.y * (delta - luma);
  if (sampleColor.a > 0.) {
    vec2 r = stepUV * (2.4 * sampleColor.a);
    vec3 disk = .25 * (texture(image, p + r).rgb + texture(image, p - r).rgb
                     + texture(image, p + vec2(r.x,-r.y)).rgb
                     + texture(image, p - vec2(r.x,-r.y)).rgb);
    filtered = mix(filtered, disk, .70 * sampleColor.a);
  }
  pixel = vec4(filtered * gain, 1.);
}"""
_SHADOW_VERTEX = """#version 330
in vec3 p; in float group_id; uniform mat4 bones[48], vp;
uniform float segment[48], table_z;
out float height; flat out float opacity;
void main() {
  vec4 pt = bones[int(group_id)] * vec4(p, 1);
  height = pt.z - table_z;
  opacity = segment[int(group_id)] >= 3. ? .42 : 1.;
  gl_Position = vp * pt;
}"""
_SHADOW_FRAGMENT = """#version 330
in float height; flat in float opacity; out float coverage;
void main() { coverage = opacity * smoothstep(0., .003, height); }"""
# Second pass: metric distance along the cube-face axis and the segmentation id of the rigid group.
_AUX_VERTEX = """#version 330
in vec3 p; in float group_id; uniform mat4 bones[48], vp; uniform float segment[48];
out float axial_m; flat out float segment_id;
void main() {
  gl_Position = vp * bones[int(group_id)] * vec4(p, 1);
  axial_m = gl_Position.w; segment_id = segment[int(group_id)];
}"""
_AUX_FRAGMENT = """#version 330
in float axial_m; flat in float segment_id; out vec4 pixel;
void main() { pixel = vec4(axial_m, segment_id, 0., 1.); }"""


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _axes(forward, down) -> np.ndarray:
    """Rotation whose columns are the optical x (right), y (down) and z (forward) axes."""
    f = _unit(forward)
    x = _unit(np.cross(down, f))
    return np.column_stack([x, np.cross(f, x), f])


def _view_matrix(orientation: np.ndarray, eye: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = orientation.T
    T[:3, 3] = -orientation.T @ eye
    return T


def _packed(matrix: np.ndarray) -> bytes:
    return np.ascontiguousarray(np.swapaxes(matrix, -1, -2), dtype="f4").tobytes()


_CUBE_FACES = tuple(
    _axes(forward, down)
    for forward, down in (
        ((0, 0, 1), (0, 1, 0)),
        ((1, 0, 0), (0, 1, 0)),
        ((-1, 0, 0), (0, 1, 0)),
        ((0, 1, 0), (0, 0, -1)),
        ((0, -1, 0), (0, 0, 1)),
        ((0, 0, -1), (0, 1, 0)),
    )
)
# 90 degree frustum with w = distance along the face axis; near 2 mm, far 10 m.
_FACE_PROJECTION = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1.0004, -2 * _NEAR_M], [0, 0, 1, 0.0]]
)


def _fluted_cap(vertices: np.ndarray, cap_id: int) -> np.ndarray:
    """Replace only the GL45 exterior, retaining the scan's underside and internal threads."""
    triangles = vertices.reshape(-1, 3, 15)
    cap = triangles[:, 0, 12] == cap_id
    shell = triangles[cap]
    radii = np.linalg.norm(shell[:, :, :2], axis=2)
    # The underside annulus joins the thread wall at 22.6 mm to a 25 mm outer loop.
    keep = radii.min(axis=1) < 0.024
    bottom = shell[keep].reshape(-1, 15)
    rim = np.unique(bottom[np.linalg.norm(bottom[:, :2], axis=1) > 0.024, :3], axis=0)

    # Wrist training views (human-bottle-unscrew 0005/0009) suggest ~4 mm pitch.
    # Duplicate the seam so interpolated UVs never run backwards across an entire turn.
    flutes = 42
    cycles = np.linspace(0.0, flutes, flutes * 8 + 1)
    angle = cycles * (2 * np.pi / flutes)
    radial = np.column_stack((np.cos(angle), np.sin(angle)))
    radial[-1] = radial[0]
    valley = 0.5 - 0.5 * np.cos(2 * np.pi * cycles)
    # Height, crest radius (mm), relief fraction, outward normal elevation (degrees).
    # Smooth foot, raised lip, rounded flute ends, then the shoulder and flat lid.
    profile = [
        (-12.5, 25.0, 0.0, -50.0),
        (-11.6, 26.9, 0.0, -30.0),
        (-11.0, 27.0, 0.0, 0.0),
        (-8.0, 27.0, 0.0, 0.0),
        (-7.5, 27.0, 0.0, 45.0),
        (-7.0, 27.0, 0.85, 12.0),
        (-6.0, 27.0, 1.0, 0.0),
        (9.7, 27.0, 1.0, 0.0),
        (10.8, 26.9, 0.82, 17.0),
        (11.7, 26.0, 0.0, 46.0),
        (12.5, 25.0, 0.0, 90.0),
        (12.5, 0.0, 0.0, 90.0),
    ]
    rings = np.tile(shell[0, 0], (len(profile), len(angle), 1))
    for ring, (z, radius, amplitude, slope) in zip(rings, profile):
        ring[:, :2] = radial * ((radius - 0.9 * amplitude * valley) / 1000)[:, None]
        ring[:, 2] = z / 1000
        ring[:, 3:5] = radial * np.cos(np.radians(slope))
        ring[:, 5] = np.sin(np.radians(slope))
        ring[:, 13] = cycles
        ring[:, 14] = amplitude
    # Stitch to the exact irregular bottom loop. Repeated points form triangle fans.
    direction = rim[:, :2] / np.linalg.norm(rim[:, :2], axis=1, keepdims=True)
    rings[0, :, :3] = rim[(radial @ direction.T).argmax(axis=1)]
    quads = np.stack((rings[:-1, :-1], rings[:-1, 1:], rings[1:, 1:], rings[1:, :-1]), axis=2)
    outer = quads[:, :, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 15)
    outer = outer[
        np.any(outer[:, 0, :3] != outer[:, 1, :3], axis=1)
        & np.any(outer[:, 1, :3] != outer[:, 2, :3], axis=1)
    ]
    return np.concatenate((triangles[~cap], shell[keep], outer)).reshape(-1, 15)


def segmentation_id_for_group(name: str) -> int:
    if name == "cap":
        return SEG_CAP
    if name == "bottle":
        return SEG_BOTTLE
    if name in ("static", "world"):
        return SEG_WORKCELL
    return SEG_ROBOT


def overview_camera_pose() -> np.ndarray:
    """Fixed third-person camera looking at both hands and the work surface."""
    T = np.eye(4)
    eye = np.asarray(OVERVIEW_EYE)
    T[:3, :3] = _axes(np.asarray(OVERVIEW_TARGET) - eye, (0, 0, -1))
    T[:3, 3] = eye
    return T


@dataclass
class CameraRender:
    """One camera's simulated frame."""

    rgb: np.ndarray  # (H, W, 3) uint8
    # (H, W) float32 distance along the optical axis; 0 where nothing is hit, negative for fisheye
    # rays more than 90 deg off axis.
    depth_m: np.ndarray | None
    range_m: (
        np.ndarray | None
    )  # (H, W) float32 distance along the pixel ray; 0 where nothing is hit
    segmentation: np.ndarray | None  # (H, W) uint8 SEG_* ids
    valid: np.ndarray  # (H, W) bool pixels inside the calibrated lens model
    T_world_cam: np.ndarray  # (4, 4) optical frame (x right, y down, z forward)

    @property
    def cap_mask(self) -> np.ndarray:
        if self.segmentation is None:
            raise ValueError("this frame was rendered without the segmentation pass")
        return self.segmentation == SEG_CAP


@dataclass
class _View:
    name: str
    size: tuple[int, int]  # (width, height)
    rays: np.ndarray  # (H, W, 3) unit rays in the optical frame
    valid: np.ndarray
    faces: list[np.ndarray]
    face_pixels: int
    scissors: list[tuple[int, int, int, int]]
    map_x: np.ndarray
    map_y: np.ndarray
    axial_to_range: np.ndarray  # (H, W) 1 / cos(angle between pixel ray and its face axis)
    multisample: moderngl.Framebuffer | None
    color: moderngl.Framebuffer
    aux: moderngl.Framebuffer
    lens: moderngl.Texture
    measurements: moderngl.Framebuffer


def _profile_path(profile):
    if profile == "auto":
        profile = os.getenv("METAMORPHYSICS_VISUAL_PROFILE", "auto")
    if profile == "auto":
        return DEFAULT_VISUAL_PROFILE
    return None if profile in (None, "off") else Path(profile)


class _Sensor:
    """Per-camera lens, GPU sensor response and asynchronous host transfer."""

    def __init__(self, ctx, view, params, assets, rng):
        self.params = params
        name = view.name
        width, height = view.size
        self.tone = ctx.texture((256, 1), 3, assets[name + "_tone"].tobytes())
        self.tone.repeat_x = False
        self.fixed = "center" not in params
        planes = np.zeros((1, 1, 1, 4), "u1")
        if self.fixed:
            plate = cv2.resize(assets[name + "_plate"], view.size)
            self.plate = ctx.texture(view.size, 3, plate.tobytes())
        else:
            planes = assets[name + "_planes"]
            self.plate = ctx.texture(view.size, 3, view.rays.astype("f4").tobytes(), dtype="f4")
        self.planes = ctx.texture_array(planes.shape[:3][::-1], 4, planes.tobytes())
        self.planes.repeat_x = self.planes.repeat_y = False
        self.image = ctx.texture(view.size, 4)
        self.image.repeat_x = self.image.repeat_y = False
        self.frame = ctx.framebuffer(self.image)
        self.output = ctx.framebuffer(ctx.texture(view.size, 4))
        self.transfer = ctx.buffer(reserve=width * height * 4, dynamic=True)
        self.gain = np.ones(3)
        self.sigma = params["sigma"] * width / 320
        self.quality = params["quality"]
        if rng is not None:
            # Sample once per rig, avoiding unrelated color flicker between control ticks.
            std = params["dr_std"]
            self.gain = np.exp(rng.normal(0, std) + rng.normal(0, std / 2, 3))
            self.sigma *= np.exp(rng.normal(0, std))
            self.quality = int(np.clip(round(self.quality * np.exp(rng.normal(0, std))), 1, 100))

        # Model the bandwidth of the native 4:2:0 images at policy resolution.
        # Luma follows the measured optical PSF. Only chroma gets an extra
        # low-pass term for subsampling and the fitted quantization quality.
        # Integrate a triangular pixel footprint (variance 1/6 px²)
        # in addition to the extra blur estimated on training edges.
        variance = self.sigma**2 + 1.0 / 6.0
        self.radius = max(0.65, np.sqrt(variance))
        luma = min(1.0, variance / self.radius)
        self.bandwidth = (luma, min(1.0, luma + 0.5 + (100 - self.quality) / 100))

    def bind(self, program, pose):
        self.tone.use(2)
        self.planes.use(3)
        program["mode"] = 1 if self.fixed else 2
        program["optical"].value = tuple(pose[:3, 2])
        if not self.fixed:
            program["room_center"].value = tuple(self.params["center"])
        program["cap_side"].value = tuple(self.params["cap"][0])
        program["cap_top"].value = tuple(self.params["cap"][1])
        program["glass_white"].value = tuple(self.params["glass"])
        program["shadow_strength"] = self.params["shadow"]
        program["vignette"] = self.params["vignette"]

    def resolve(self, view, pose, resolve, sensor):
        view.color.color_attachments[0].use(4)
        view.color.depth_attachment.use(9)
        view.lens.use(5)
        self.plate.use(6)
        resolve.program["fixed_view"] = self.fixed
        if not self.fixed:
            resolve.program["rotation"].write(_packed(pose[:3, :3]))
        self.frame.use()
        resolve.render(vertices=3)
        self.image.use(7)
        self.output.use()
        sensor.program["gain"].value = tuple(self.gain)
        sensor.program["bandwidth"].value = self.bandwidth
        sensor.program["radius"] = self.radius
        sensor.render(vertices=3)
        self.output.read_into(self.transfer, components=4)

    def read(self, view):
        rgba = np.frombuffer(self.transfer.read(), "u1").reshape(*view.valid.shape, 4)
        rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
        p = self.params
        if p["exposure"]:
            measured = sum(cv2.mean(rgb)[:3]) / (3 * 255)
            correction = p["exposure"] * np.log(max(measured, 1 / 255) / p["reference"])
            gain = np.exp(np.clip(correction, -2 * p["dr_std"], 2 * p["dr_std"]))
            rgb = cv2.convertScaleAbs(rgb, alpha=gain)
        rgb[~view.valid] = 0
        return rgb


class WorkcellRenderer:
    """Render calibrated policy cameras and an overview with ModernGL.

    visual_profile="auto" checks METAMORPHYSICS_VISUAL_PROFILE, then the
    bundled train fit in configs/visual_profile.npz. Pass None to force legacy
    materials, or a path to require a different train fit.
    visual_dr samples camera responses once per rig from the fitted variation.
    """

    def __init__(
        self,
        bundle: AssetBundle | None = None,
        *,
        policy_size: tuple[int, int] = (320, 240),
        overview_size: tuple[int, int] = (640, 480),
        cameras: Iterable[str] = POLICY_CAMERAS,
        overview: bool = True,
        policy_face_pixels: int | None = None,
        overview_face_pixels: int = 1152,
        samples: int = 4,
        visual_profile: str | Path | None = "auto",
        visual_dr: bool = False,
        seed: int | None = None,
    ):
        self.bundle = bundle if bundle is not None else load_asset_bundle()
        self.policy_size = tuple(policy_size)
        if policy_face_pixels is None:
            policy_face_pixels = round(1.2 * policy_size[0])
        self.policy_face_pixels = policy_face_pixels
        self.overview_size = tuple(overview_size)
        self.visual_profile = _profile_path(visual_profile)
        self.visual_dr = visual_dr
        self.visual_dr_seed = seed if visual_dr else None
        self._sensors = {}
        if visual_dr and self.visual_profile is None:
            raise ValueError("visual_dr requires a fitted visual profile")
        self.ctx = self._create_context()
        with self.ctx:
            ctx = self.ctx
            self._program = ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
            self._shadow_program = ctx.program(
                vertex_shader=_SHADOW_VERTEX, fragment_shader=_SHADOW_FRAGMENT
            )
            self._aux_program = ctx.program(
                vertex_shader=_AUX_VERTEX, fragment_shader=_AUX_FRAGMENT
            )
            sample = ctx.program(vertex_shader=_RESOLVE_VERTEX, fragment_shader=_SAMPLE_FRAGMENT)
            sample["atlas"], sample["lens"] = 4, 5
            self._sample = ctx.vertex_array(sample, [])
            data = np.load(self.bundle.visual_npz_path)
            self.groups = [str(name) for name in data["groups"]]
            if len(self.groups) > _MAX_GROUPS:
                raise ValueError(
                    f"visual asset has {len(self.groups)} rigid groups; at most {_MAX_GROUPS}"
                )
            self.visual_revision = str(data["revision"]) if "revision" in data.files else ""
            self._color_geometry, self._aux_geometry = [], []
            for name in ("opaque", "glass"):
                vertices = np.ascontiguousarray(data[name], dtype=np.float32)
                if vertices.ndim != 2 or vertices.shape[1] != 15:
                    raise ValueError(f"{name} vertices must be (N, 15), got {vertices.shape}")
                if name == "opaque" and "cap" in self.groups:
                    vertices = _fluted_cap(vertices, self.groups.index("cap"))
                if name == "opaque" and self.visual_profile is not None:
                    # The reconstruction collapsed wrist brackets and palm into
                    # dark shell materials. Restore the gray link7 finish
                    # from the URDF and distinguish anodized hands from TPU.
                    groups = vertices[:, 12].astype(int)
                    for i, group in enumerate(self.groups):
                        if group.endswith("_link7"):
                            vertices[groups == i, 6:11] = (0.28, 0.30, 0.31, 0.78, 0.36)
                        elif group.endswith("_hand"):
                            vertices[groups == i, 11] = 5
                buffer = ctx.buffer(vertices.tobytes())
                self._color_geometry.append(
                    ctx.vertex_array(
                        self._program,
                        [
                            (
                                buffer,
                                "3f 3f 3f f f f f 2f",
                                "p",
                                "n",
                                "col",
                                "metal",
                                "rough",
                                "tag",
                                "group_id",
                                "texcoord",
                            )
                        ],
                    )
                )
                self._aux_geometry.append(
                    ctx.vertex_array(self._aux_program, [(buffer, "3f 36x 1f 8x", "p", "group_id")])
                )
                if name == "opaque":
                    caster = buffer
                    if self.visual_profile is not None:
                        # Stationary occlusion is already present in the training plates.
                        moving = np.array(
                            [segmentation_id_for_group(g) != SEG_WORKCELL for g in self.groups]
                        )
                        caster = ctx.buffer(vertices[moving[vertices[:, 12].astype(int)]].tobytes())
                    self._shadow_caster = ctx.vertex_array(
                        self._shadow_program, [(caster, "3f 36x 1f 8x", "p", "group_id")]
                    )
            data.close()
            paper = cv2.imread(str(self.bundle.worktop_texture_path))
            if paper is None:
                raise FileNotFoundError(self.bundle.worktop_texture_path)
            paper = np.ascontiguousarray(paper[::-1, :, ::-1])
            self._paper = ctx.texture((paper.shape[1], paper.shape[0]), 3, paper.tobytes())
            self._paper.build_mipmaps()
            self._program["paper"] = 0
            self._program["shadow"] = 1
            self._program["tone"] = 2
            self._program["room"] = 3
            # macOS OpenGL validates even samplers in branches disabled by a uniform.
            self._empty_room = ctx.texture_array((1, 1, 1), 4)
            self._shadow = ctx.depth_texture((768, 768))
            self._shadow.compare_func = ""
            self._penumbra = ctx.texture(self._shadow.size, 1)
            self._penumbra.repeat_x = self._penumbra.repeat_y = False
            self._program["penumbra"] = 8
            self._shadow_fbo = ctx.framebuffer(self._penumbra, self._shadow)
            segment = np.zeros(_MAX_GROUPS, dtype="f4")
            segment[: len(self.groups)] = [segmentation_id_for_group(name) for name in self.groups]
            self._shadow_program["segment"].write(segment.tobytes())
            self._aux_program["segment"].write(segment.tobytes())
            self._program["segment"].write(segment.tobytes())
            self._views: dict[str, _View] = {}
            self._mounts: dict[str, tuple[str, np.ndarray]] = {}
            for name in cameras:
                calibration = self.bundle.cameras[name]
                rays, valid = pixel_rays(calibration, *self.policy_size)
                self._mounts[name] = (calibration.parent_link, np.asarray(calibration.T_parent_cam))
                self._views[name] = self._build_view(
                    name, self.policy_size, rays, valid, policy_face_pixels, samples
                )
            if overview:
                width, height = self.overview_size
                yy, xx = np.indices((height, width))
                scale = OVERVIEW_FOCAL_PX * width / 640.0
                rays = np.stack(
                    (
                        (xx - (width - 1) / 2) / scale,
                        (yy - (height - 1) / 2) / scale,
                        np.ones((height, width)),
                    ),
                    axis=-1,
                )
                rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
                self._overview_frame = ctx.framebuffer(ctx.texture(self.overview_size, 4))
                self._views[OVERVIEW] = self._build_view(
                    OVERVIEW,
                    self.overview_size,
                    rays,
                    np.ones((height, width), bool),
                    overview_face_pixels,
                    samples,
                )
            self._overview_pose = overview_camera_pose()
            light = np.asarray(LIGHT_POSITION)
            if self.visual_profile is not None:
                rng = np.random.default_rng(seed) if visual_dr else None
                with np.load(self.visual_profile) as assets:
                    meta = json.loads(str(assets["metadata"]))
                    for name, view in self._views.items():
                        if name != OVERVIEW:
                            self._sensors[name] = _Sensor(
                                ctx, view, meta["cameras"][name], assets, rng
                            )
                    self._overview_material = meta["cameras"]["waist_cam"]
                    light = np.array([0.25, 0.0, 0.27]) + 1.7 * np.array(meta["lamp_direction"])
                resolve = ctx.program(
                    vertex_shader=_RESOLVE_VERTEX, fragment_shader=_RESOLVE_FRAGMENT
                )
                resolve["atlas"], resolve["lens"], resolve["plate"] = 4, 5, 6
                resolve["room"] = 3
                resolve["scene_depth"] = 9
                self._resolve = ctx.vertex_array(resolve, [])
                sensor = ctx.program(
                    vertex_shader=_RESOLVE_VERTEX, fragment_shader=_SENSOR_FRAGMENT
                )
                sensor["image"] = 7
                self._sensor_pass = ctx.vertex_array(sensor, [])
            self._program["light_pos"].value = tuple(light)
            lamp = _axes(np.array([0.25, 0.0, 0.27]) - light, (0, 0, -1))
            lamp_matrix = np.diag([1.15, 1.15, 0.5, 1.0]) @ _view_matrix(lamp, light)
            lamp_matrix[2, 3] -= 1
            self._shadow_program["vp"].write(_packed(lamp_matrix))
            self._program["lamp"].write(_packed(lamp_matrix))

    @staticmethod
    def _create_context() -> moderngl.Context:
        if not sys.platform.startswith("linux"):
            return moderngl.create_standalone_context(require=330)
        ctx = moderngl.create_standalone_context(require=330, backend="egl")
        egl = ctypes.CDLL("libEGL.so.1")
        egl.eglGetCurrentDisplay.restype = ctypes.c_void_p
        renderer = ctx.info["GL_RENDERER"]
        if not egl.eglGetCurrentDisplay() or any(
            word in renderer.lower()
            for word in ("llvmpipe", "softpipe", "swrast", "software", "swiftshader")
        ):
            ctx.release()
            raise RuntimeError(f"Hardware EGL context required, got {renderer}")
        return ctx

    def _build_view(self, name, size, rays, valid, face_pixels, samples) -> _View:
        width, height = size
        in_face = np.stack(
            [rays @ face for face in _CUBE_FACES]
        )  # (6, H, W, 3) ray in each face frame
        index = in_face[..., 2].argmax(axis=0)
        index[~valid] = -1
        map_x = np.full((height, width), -2.0, dtype=np.float32)
        map_y = np.full((height, width), -2.0, dtype=np.float32)
        axial_to_range = np.ones((height, width), dtype=np.float32)
        faces, scissors = [], []
        for face_id in np.unique(index[index >= 0]):
            mask = index == face_id
            local = in_face[face_id][mask]
            tile = len(faces)
            faces.append(_CUBE_FACES[face_id])
            uv = (0.5 + 0.5 * local[:, :2] / local[:, 2:]) * face_pixels - 0.5
            uv = np.clip(uv, 0, face_pixels - 1)
            map_x[mask] = uv[:, 0] + tile * face_pixels
            map_y[mask] = uv[:, 1]
            axial_to_range[mask] = 1.0 / local[:, 2]
            # Most peripheral faces contribute only a narrow strip of the lens.
            # Include the whole bilinear footprint and preserve the exact projection.
            x, y = np.maximum(0, np.floor(uv.min(0)).astype(int) - 1)
            u, v = np.minimum(face_pixels, np.ceil(uv.max(0)).astype(int) + 2)
            scissors.append((int(tile * face_pixels + x), int(y), int(u - x), int(v - y)))
        atlas = (face_pixels * max(len(faces), 1), face_pixels)
        ctx = self.ctx
        depth = ctx.depth_texture(atlas)
        depth.compare_func = ""
        depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        color = ctx.framebuffer(ctx.texture(atlas, 4), depth)
        multisample = None
        if samples > 1:
            multisample = ctx.framebuffer(
                ctx.renderbuffer(atlas, 4, samples=samples),
                ctx.depth_renderbuffer(atlas, samples=samples),
            )
        aux = ctx.framebuffer(ctx.texture(atlas, 2, dtype="f4"), ctx.depth_renderbuffer(atlas))
        # Store both bilinear coordinates and the exact nearest pixel. Computing
        # nearest in advance preserves OpenCV's half-even tie breaking for ids.
        lens = np.stack(
            (
                (map_x + 0.5) / atlas[0],
                (map_y + 0.5) / atlas[1],
                np.rint(map_x).clip(min=0),
                np.rint(map_y).clip(min=0),
            ),
            axis=-1,
        )
        return _View(
            name,
            (width, height),
            rays,
            valid,
            faces,
            face_pixels,
            scissors,
            map_x,
            map_y,
            axial_to_range,
            multisample,
            color,
            aux,
            ctx.texture(size, 4, lens.tobytes(), dtype="f4"),
            ctx.framebuffer(ctx.texture(size, 2, dtype="f4")),
        )

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(self._views)

    def camera_pose(self, name: str, link_poses: Mapping[str, np.ndarray]) -> np.ndarray:
        """World pose of a camera's optical frame for the given link poses."""
        if name == OVERVIEW:
            return self._overview_pose.copy()
        parent, mount = self._mounts[name]
        return np.asarray(link_poses[parent]) @ mount

    def _bones(self, link_poses: Mapping[str, np.ndarray]) -> bytes:
        bones = np.tile(np.eye(4), (_MAX_GROUPS, 1, 1))
        for i, group in enumerate(self.groups):
            if group in link_poses:
                bones[i] = link_poses[group]
            elif group not in ("static", "world"):
                raise KeyError(f"no pose for rendered link {group!r}")
        return _packed(bones)

    def _draw_faces(
        self, view: _View, program, geometry, pose: np.ndarray, blend_glass: bool
    ) -> None:
        ctx = self.ctx
        eye = pose[:3, 3]
        if blend_glass:
            program["eye"].value = tuple(float(v) for v in eye)
        for tile, face in enumerate(view.faces):
            ctx.viewport = (tile * view.face_pixels, 0, view.face_pixels, view.face_pixels)
            ctx.scissor = view.scissors[tile]
            program["vp"].write(_packed(_FACE_PROJECTION @ _view_matrix(pose[:3, :3] @ face, eye)))
            geometry[0].render()
            if blend_glass:
                ctx.enable(moderngl.BLEND)
                ctx.blend_func = (
                    moderngl.SRC_ALPHA,
                    moderngl.ONE_MINUS_SRC_ALPHA,
                    moderngl.ONE,
                    moderngl.ONE_MINUS_SRC_ALPHA,
                )
                geometry[1].render()
                ctx.disable(moderngl.BLEND)
            else:
                geometry[1].render()
        ctx.scissor = None

    def _sample_atlas(self, view, source, target, *, nearest):
        source.color_attachments[0].use(4)
        view.lens.use(5)
        target.use()
        self._sample.program["nearest"] = nearest
        self._sample.render(vertices=3)

    def render(
        self,
        link_poses: Mapping[str, np.ndarray],
        *,
        cameras: Iterable[str] | None = None,
        aux: bool = True,
        camera_overrides: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, CameraRender]:
        """Render RGB (and, with ``aux``, metric depth + segmentation) for the requested cameras.

        ``link_poses`` maps every rendered link (robot links, ``bottle``, ``cap``) to its 4x4 world
        transform. ``camera_overrides`` replaces a camera's optical-frame world pose, which renders a
        candidate viewpoint without moving the link it is mounted on.
        """
        names = list(self._views if cameras is None else cameras)
        for name in names:
            if name not in self._views:
                raise KeyError(f"unknown camera {name!r}; have {self.camera_names}")
        out: dict[str, CameraRender] = {}
        transfers = {}
        with self.ctx:
            ctx = self.ctx
            ctx.enable(moderngl.DEPTH_TEST)
            table_z = float(self.bundle.table_top_z_m)
            if "static" in link_poses:
                table_z += float(link_poses["static"][2, 3])
            self._program["table_z"] = self._shadow_program["table_z"] = table_z
            bones = self._bones(link_poses)
            for program in (self._program, self._shadow_program, self._aux_program):
                program["bones"].write(bones)
            if self.visual_profile is not None:
                bottle = np.asarray(link_poses["bottle"])
                self._program["bottle_base"].value = tuple(
                    bottle[:3, 3] - BODY_CENTER_M * bottle[:3, 2]
                )
            self._shadow_fbo.use()
            ctx.viewport = (0, 0, 768, 768)
            self._shadow_fbo.clear(depth=1.0)
            self._shadow_caster.render()
            if self.visual_profile is not None:
                self._penumbra.build_mipmaps(max_level=3)
            self._penumbra.use(8)
            self._paper.use(0)
            self._shadow.use(1)
            self._paper.use(2)
            self._empty_room.use(3)
            for name in names:
                view = self._views[name]
                pose = self.camera_pose(name, link_poses)
                if camera_overrides is not None and name in camera_overrides:
                    pose = np.asarray(camera_overrides[name], dtype=np.float64)
                sensor = self._sensors.get(name)
                if (
                    sensor
                    and sensor.fixed
                    and camera_overrides is not None
                    and name in camera_overrides
                ):
                    sensor = None  # A fixed plate is valid only at its training pose.
                if sensor:
                    sensor.bind(self._program, pose)
                elif name == OVERVIEW and self.visual_profile is not None:
                    p = self._overview_material
                    self._program["mode"] = 3
                    self._program["cap_side"].value = tuple(p["cap"][0])
                    self._program["cap_top"].value = tuple(p["cap"][1])
                    self._program["glass_white"].value = tuple(p["glass"])
                    self._program["shadow_strength"] = p["shadow"]
                    self._program["vignette"] = 0.0
                else:
                    self._program["mode"] = 0
                target = view.multisample or view.color
                target.use()
                ctx.viewport = (0, 0, target.width, target.height)
                if sensor:
                    target.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                else:
                    target.clear(0.56, 0.55, 0.54, 1.0, depth=1.0)
                self._draw_faces(view, self._program, self._color_geometry, pose, True)
                if view.multisample is not None:
                    ctx.copy_framebuffer(view.color, view.multisample)
                shape = (view.color.height, view.color.width)
                if sensor:
                    sensor.resolve(view, pose, self._resolve, self._sensor_pass)
                    transfers[name] = sensor
                    rgb = None  # filled after all views have been submitted
                elif name == OVERVIEW and self.visual_profile is not None:
                    self._sample_atlas(view, view.color, self._overview_frame, nearest=False)
                    pixels = self._overview_frame.read(components=4)
                    rgba = np.frombuffer(pixels, "u1").reshape(*view.valid.shape, 4)
                    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
                else:
                    atlas = np.frombuffer(
                        view.color.read(components=3, alignment=1), np.uint8
                    ).reshape(*shape, 3)
                    rgb = cv2.remap(atlas, view.map_x, view.map_y, cv2.INTER_LINEAR)
                depth = distance = segmentation = None
                if aux:
                    view.aux.use()
                    ctx.viewport = (0, 0, view.aux.width, view.aux.height)
                    view.aux.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                    self._draw_faces(view, self._aux_program, self._aux_geometry, pose, False)
                    self._sample_atlas(view, view.aux, view.measurements, nearest=True)
                    raw = view.measurements.read(components=2, alignment=1, dtype="f4")
                    sampled = np.frombuffer(raw, "f4").reshape(*view.valid.shape, 2)
                    distance = (sampled[..., 0] * view.axial_to_range).astype(np.float32)
                    depth = (distance * view.rays[..., 2]).astype(np.float32)
                    segmentation = np.rint(sampled[..., 1]).astype(np.uint8)
                    distance[~view.valid] = 0.0
                    depth[~view.valid] = 0.0
                    segmentation[~view.valid] = SEG_BACKGROUND
                out[name] = CameraRender(
                    rgb, depth, distance, segmentation, view.valid.copy(), pose.copy()
                )
            # Queue all draws and pixel transfers before waiting for a readback.
            for name, sensor in transfers.items():
                out[name].rgb = sensor.read(self._views[name])
        return out

    def render_quartet(
        self,
        link_transforms: Mapping[str, np.ndarray],
        bottle_pose: np.ndarray,
        cap_pose: np.ndarray,
        return_depth: bool = False,
        return_seg: bool = False,
    ):
        """Return RGB by camera or a tuple of requested maps (RGB, [depth], [seg]).

        Inputs are 4x4 world-from-link transforms in metres. The glass mesh
        origin is 34 mm above its base along local Z and the cap is centered.
        Depth is optical Z in metres. Use render() for positive ray range.
        The overview is always excluded, even when enabled on this rig.
        """
        frames = self.render(
            {**link_transforms, "bottle": bottle_pose, "cap": cap_pose},
            cameras=POLICY_CAMERAS,
            aux=return_depth or return_seg,
        )
        rgb = {k: f.rgb for k, f in frames.items()}
        if not (return_depth or return_seg):
            return rgb
        outputs = [rgb]
        if return_depth:
            outputs.append({k: f.depth_m for k, f in frames.items()})
        if return_seg:
            outputs.append({k: f.segmentation for k, f in frames.items()})
        return tuple(outputs)

    def render_rgb(
        self, link_poses: Mapping[str, np.ndarray], cameras: Iterable[str] | None = None
    ) -> dict[str, np.ndarray]:
        """RGB only (skips the depth / segmentation pass)."""
        return {
            name: frame.rgb
            for name, frame in self.render(link_poses, cameras=cameras, aux=False).items()
        }

    def close(self) -> None:
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def policy_mosaic(
    images: Mapping[str, np.ndarray], order: Iterable[str] = POLICY_CAMERAS
) -> np.ndarray:
    """2 x 2 mosaic (waist, chest / left wrist, right wrist) of same-size RGB frames."""
    tiles = [np.asarray(images[name]) for name in order]
    if len(tiles) != 4 or len({tile.shape for tile in tiles}) != 1:
        raise ValueError("policy_mosaic needs four frames of one shape")
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def render_pathtracer_still(
    link_transforms: Mapping[str, np.ndarray],
    bottle_pose: np.ndarray,
    cap_pose: np.ndarray,
    *,
    bundle: AssetBundle | None = None,
    size: tuple[int, int] = (1280, 960),
    samples: int = 128,
    device: int = 0,
    camera_pose: np.ndarray | None = None,
) -> np.ndarray:
    """Offline pinhole overview via Bullet 4's CUDA TinyPathTracer.

    This uses the mesh materials and a broad overhead light. The calibrated
    policy lenses, fitted ISP and background plates belong to the EGL path.
    Requires the optional pytinypathtracer binding and CUDA kernels or NVRTC.
    """
    if samples < 1:
        raise ValueError("At least one path tracing sample is required")
    try:
        from metamorphysics import pytinypathtracer as pt
    except ImportError:
        try:
            import pytinypathtracer as pt
        except ImportError as exc:
            raise RuntimeError("Build Bullet 4's optional pytinypathtracer binding") from exc

    bundle = bundle or load_asset_bundle()
    width, height = size
    r = pt.TinyHeadlessRenderer(width, height, device)
    paper = cv2.imread(str(bundle.worktop_texture_path))
    if paper is None:
        raise FileNotFoundError(bundle.worktop_texture_path)
    texture = r.register_texture(paper[:, :, ::-1].ravel(), paper.shape[1], paper.shape[0], True)
    transforms = {
        "static": np.eye(4),
        "world": np.eye(4),
        **link_transforms,
        "bottle": bottle_pose,
        "cap": cap_pose,
    }
    vec = pt.TinyVector3f
    with np.load(bundle.visual_npz_path) as mesh:
        groups = list(mesh["groups"])
        for part in ("opaque", "glass"):
            a = mesh[part]
            if part == "opaque":
                a = _fluted_cap(a, groups.index("cap"))
            # Bake transforms, then batch triangles by the scan's material.
            bones = np.asarray([transforms[g] for g in groups], dtype="f4")
            T = bones[a[:, 12].astype(int)]
            vertices = np.ones((len(a), 9), dtype="f4")
            vertices[:, :3] = np.einsum("nij,nj->ni", T[:, :3, :3], a[:, :3]) + T[:, :3, 3]
            vertices[:, 4:7] = np.einsum("nij,nj->ni", T[:, :3, :3], a[:, 3:6])
            vertices[:, 7:] = a[:, 13:]
            mats, ids = np.unique(a[::3, 6:12], axis=0, return_inverse=True)
            for idx, mat in enumerate(mats):
                rgb = np.clip(mat[:3], 0, 1) ** (1 / 2.2)
                metal, rough, tag = mat[3:]
                v = vertices.reshape(-1, 3, 9)[ids.ravel() == idx].reshape(-1, 9)
                shape = r.register_shape(
                    v.ravel(), np.arange(len(v), dtype="i4"), texture if tag == 1 else -1, True
                )
                if part == "glass":
                    r.set_shape_material(shape, pt.MATERIAL_GLASS, 1.47)
                    rgb = (0.98, 0.995, 1.0)
                elif metal > 0.5:
                    r.set_shape_material(shape, pt.MATERIAL_METAL, float(rough))
                elif tag == 1:
                    rgb = (1.0, 1.0, 1.0)
                r.register_graphics_instance(
                    shape,
                    vec(0, 0, 0),
                    pt.TinyQuaternionf(0, 0, 0, 1),
                    vec(*rgb),
                    vec(1, 1, 1),
                    1.0,
                    True,
                )
    r.write_transforms()
    pose = overview_camera_pose() if camera_pose is None else camera_pose
    # OpenCV right/down/forward to OpenGL right/up/back, column-major.
    view = np.diag([1, -1, -1, 1]) @ np.linalg.inv(pose)
    f = 2 * OVERVIEW_FOCAL_PX / 640
    near, far = 0.002, 10.0
    projection = np.array(
        [
            [f, 0, 0, 0],
            [0, f * width / height, 0, 0],
            [0, 0, (far + near) / (near - far), 2 * near * far / (near - far)],
            [0, 0, -1, 0],
        ]
    )
    r.view_matrix = view.T.ravel().tolist()
    r.projection_matrix = projection.T.ravel().tolist()
    tracer = r.path_tracer
    tracer.scale = 1.0
    tracer.converge = True
    tracer.converge_after = 0.0
    tracer.tonemap = pt.TONEMAP_ACES
    tracer.specular_bounces = 12
    tracer.set_lamp((0.05, 0.5, 1.6), (0.8, 0, 0), (0, -0.8, 0), (10.0, 9.8, 9.6))
    tracer.set_sky(*[(0.35, 0.38, 0.42)] * 3)
    tracer.disable_sun()
    for _ in range(samples):
        r.render_scene()
        if not r.path_tracing:
            raise RuntimeError(tracer.last_error)
    tracer.synchronize()
    return tracer.read_pixels()[..., :3].copy()
