import json
import uuid
import time
import shutil
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

BASE_DIR = Path.cwd()
OUT_DIR = BASE_DIR / "Mifjpn-PT-Bedrock-Shader"
MCPACK_PATH = BASE_DIR / "Mifjpn-PT-Bedrock-Shader.mcpack"

# Optical constants ported from Mifjpn-PT
SUN_ORBITAL_OFFSET = 325.0  # sunPathRotation = -35.0 deg
TORCH_HEX = "#FF8538"       # vec3(1.0, 0.52, 0.22)
WATER_HEX = "#268CD9"       # custom water absorption
CLOUD_COVERAGE = 0.52
VIBRANCE = 0.05

def write_json_nobom(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")

def open_toe_filmic(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0)
    return np.clip((x * (2.20 * x + 0.16)) / (x * (2.15 * x + 0.65) + 0.14), 0.0, 1.0)

def tonemap_and_grade(hdr: np.ndarray) -> np.ndarray:
    c = np.maximum(hdr, 0.0)
    lum = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    lum_tm = open_toe_filmic(lum)
    lum_path = c * (lum_tm[..., None] / np.maximum(lum[..., None], 1e-4))
    rgb_path = open_toe_filmic(c)
    blended = lum_path * 0.58 + rgb_path * 0.42
    max_ch = np.max(blended, axis=-1, keepdims=True)
    blended = np.where(max_ch > 1.0, blended / np.maximum(max_ch, 1e-4), blended)
    col = np.clip(blended, 0.0, 1.0)

    y = (0.2126 * col[..., 0] + 0.7152 * col[..., 1] + 0.0722 * col[..., 2])[..., None]
    ch = (np.max(col, axis=-1) - np.min(col, axis=-1))[..., None]
    col = np.clip(y + (col - y) * (1.0 + VIBRANCE * (1.0 - ch)), 0.0, 1.0)
    srgb = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.power(np.maximum(col, 1e-6), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0)

def hash3_np(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int = 1337) -> np.ndarray:
    n = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 374761393)
    n = (n ^ (n >> 13)) * 1274126177
    n = (n ^ (n >> 16)) & 0x7FFFFFFF
    return n.astype(np.float32) / 2147483647.0

def value_noise3_np(p: np.ndarray, seed: int = 1337) -> np.ndarray:
    pi = np.floor(p).astype(np.int64)
    pf = p - np.floor(p)
    u = pf * pf * (3.0 - 2.0 * pf)
    c000 = hash3_np(pi[..., 0],     pi[..., 1],     pi[..., 2],     seed)
    c100 = hash3_np(pi[..., 0] + 1, pi[..., 1],     pi[..., 2],     seed)
    c010 = hash3_np(pi[..., 0],     pi[..., 1] + 1, pi[..., 2],     seed)
    c110 = hash3_np(pi[..., 0] + 1, pi[..., 1] + 1, pi[..., 2],     seed)
    c001 = hash3_np(pi[..., 0],     pi[..., 1],     pi[..., 2] + 1, seed)
    c101 = hash3_np(pi[..., 0] + 1, pi[..., 1],     pi[..., 2] + 1, seed)
    c011 = hash3_np(pi[..., 0],     pi[..., 1] + 1, pi[..., 2] + 1, seed)
    c111 = hash3_np(pi[..., 0] + 1, pi[..., 1] + 1, pi[..., 2] + 1, seed)
    x00 = c000 + u[..., 0] * (c100 - c000)
    x10 = c010 + u[..., 0] * (c110 - c010)
    x01 = c001 + u[..., 0] * (c101 - c001)
    x11 = c011 + u[..., 0] * (c111 - c011)
    y0 = x00 + u[..., 1] * (x10 - x00)
    y1 = x01 + u[..., 1] * (x11 - x01)
    return y0 + u[..., 2] * (y1 - y0)

def fbm3_np(p: np.ndarray, octaves: int = 5) -> np.ndarray:
    val = np.zeros(p.shape[:-1], dtype=np.float32)
    amp, freq = 0.5, 1.0
    for i in range(octaves):
        val += amp * value_noise3_np(p * freq, seed=101 + i * 37)
        freq *= 2.03
        amp *= 0.5
    return val

def render_cubemap_face(face_idx: int, size: int = 512):
    lin = np.linspace(-1.0 + 1.0 / size, 1.0 - 1.0 / size, size, dtype=np.float32)
    u, v = np.meshgrid(lin, lin)
    if face_idx == 0:   dx, dy, dz = u, -v, np.ones_like(u)
    elif face_idx == 1: dx, dy, dz = -np.ones_like(u), -v, u
    elif face_idx == 2: dx, dy, dz = -u, -v, -np.ones_like(u)
    elif face_idx == 3: dx, dy, dz = np.ones_like(u), -v, -u
    elif face_idx == 4: dx, dy, dz = u, np.ones_like(u), v
    else:               dx, dy, dz = u, -np.ones_like(u), -v

    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dirs = np.stack([dx / norm, dy / norm, dz / norm], axis=-1)
    mu = dirs[..., 1]
    mu_pos = np.maximum(mu, 0.015)
    airmass = np.minimum(1.0 / (mu_pos + 0.15 * np.power(mu_pos + 0.05, -0.75)), 18.0)
    tau = (np.array([0.058, 0.135, 0.331], dtype=np.float32) + np.array([0.018, 0.016, 0.002], dtype=np.float32)) * airmass[..., None]
    trans = np.exp(-tau)

    zenith_hdr = np.array([0.13, 0.34, 0.88], dtype=np.float32)
    horizon_hdr = np.array([0.58, 0.74, 0.96], dtype=np.float32)
    h_mix = np.clip(1.0 - np.power(np.clip(mu, 0.0, 1.0), 0.48), 0.0, 1.0)[..., None]
    sky_hdr = (zenith_hdr * (1.0 - h_mix) + horizon_hdr * h_mix) * (0.45 + 0.65 * (1.0 - trans * 0.35))

    above = mu > 0.03
    if np.any(above):
        plane_p = dirs[..., :3] / np.maximum(mu[..., None], 0.04)
        p_sample = np.stack([plane_p[..., 0] * 1.35, np.ones_like(mu) * 1.7, plane_p[..., 2] * 1.35], axis=-1)
        n_val = fbm3_np(p_sample, octaves=5)
        thresh = 1.0 - CLOUD_COVERAGE
        cloud_d = np.clip((n_val - thresh) / max(1.0 - thresh, 1e-3), 0.0, 1.0)
        cloud_d = cloud_d * cloud_d * (3.0 - 2.0 * cloud_d)
        dist_fade = np.clip((mu - 0.04) / 0.22, 0.0, 1.0) * 0.72
        cloud_alpha = np.where(above, cloud_d * dist_fade, 0.0)[..., None]
        cloud_lit = np.array([1.12, 1.13, 1.16], dtype=np.float32) * (0.78 + 0.28 * n_val[..., None])
        sky_hdr = sky_hdr * (1.0 - cloud_alpha) + cloud_lit * cloud_alpha

    below_mix = np.clip(-mu / 0.35, 0.0, 1.0)[..., None]
    nadir_hdr = np.array([0.22, 0.31, 0.44], dtype=np.float32)
    sky_hdr = np.where(mu[..., None] < 0.0, horizon_hdr * (1.0 - below_mix) + nadir_hdr * below_mix, sky_hdr)

    srgb = tonemap_and_grade(sky_hdr)
    rgba = np.concatenate([srgb, np.ones((*srgb.shape[:2], 1), dtype=np.float32)], axis=-1)
    return face_idx, np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)

def build_procedural_environment():
    env_dir = OUT_DIR / "textures" / "environment"
    cube_dir = env_dir / "overworld_cubemap"
    cube_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in [pool.submit(render_cubemap_face, idx, 512) for idx in range(6)]:
            idx, arr = fut.result()
            Image.fromarray(arr, mode="RGBA").save(cube_dir / f"cubemap_{idx}.png", format="PNG", compress_level=4)

    s = 256
    lin = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    x, y = np.meshgrid(lin, lin)
    r = np.sqrt(x * x + y * y)
    disc_r = 0.24
    mu_sun = np.sqrt(np.clip(1.0 - (r / disc_r) ** 2, 0.0, 1.0))
    disc = np.where(r <= disc_r, 0.55 + 0.45 * np.power(mu_sun, 0.6), 0.0)
    corona = np.exp(-np.maximum(r - disc_r * 0.85, 0.0) * 5.2) * 0.55 + np.exp(-r * 2.1) * 0.16
    sun_hdr = disc[..., None] * np.array([2.4, 2.25, 2.0], dtype=np.float32) + corona[..., None] * np.array([1.25, 0.92, 0.58], dtype=np.float32)
    sun_rgb = tonemap_and_grade(sun_hdr) * np.clip(1.0 - np.power(r / 0.98, 3.0), 0.0, 1.0)[..., None]
    Image.fromarray(np.clip(np.rint(np.concatenate([sun_rgb, np.ones((s, s, 1), dtype=np.float32)], axis=-1) * 255.0), 0, 255).astype(np.uint8), mode="RGBA").save(env_dir / "sun.png", format="PNG", compress_level=4)

    cell = 128
    moon_atlas = np.zeros((cell * 2, cell * 4, 4), dtype=np.uint8)
    mlin = np.linspace(-1.0, 1.0, cell, dtype=np.float32)
    mx, my = np.meshgrid(mlin, mlin)
    mr = np.sqrt(mx * mx + my * my)
    m_rad = 0.34
    in_moon = mr <= m_rad
    mz = np.sqrt(np.clip(1.0 - (mr / m_rad) ** 2, 0.0, 1.0))
    maria = fbm3_np(np.stack([mx / m_rad * 3.5, my / m_rad * 3.5, mz * 3.5], axis=-1), octaves=4)
    albedo = 0.62 + 0.38 * np.clip((maria - 0.42) * 2.4, -0.45, 0.45)
    for phase in range(8):
        angle = (phase / 8.0) * 2.0 * np.pi
        ndotl = (mx / m_rad) * np.sin(angle) + mz * np.cos(angle)
        lit = np.where(phase == 0, 1.0, np.clip(ndotl * 4.5 + 0.15, 0.04, 1.0))
        val = np.where(in_moon, albedo * lit, np.exp(-np.maximum(mr - m_rad, 0.0) * 8.0) * 0.12)
        rgb = np.stack([val * 0.86, val * 0.92, val * 1.0], axis=-1) * np.clip(1.0 - np.power(mr / 0.96, 4.0), 0.0, 1.0)[..., None]
        gy, gx = divmod(phase, 4)
        moon_atlas[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell] = np.clip(np.rint(np.concatenate([rgb, np.ones((cell, cell, 1), dtype=np.float32)], axis=-1) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(moon_atlas, mode="RGBA").save(env_dir / "moon_phases.png", format="PNG", compress_level=4)

    cs = 256
    th = np.linspace(0.0, 2.0 * np.pi, cs, endpoint=False, dtype=np.float32)
    tu, tv = np.meshgrid(th, th)
    torus = np.stack([np.cos(tu) * 2.2, np.sin(tu) * 2.2, np.cos(tv) * 2.2 + np.sin(tv) * 1.1], axis=-1)
    c_mask = (fbm3_np(torus + 10.0, octaves=4) >= (1.0 - CLOUD_COVERAGE)).astype(np.uint8) * 255
    Image.fromarray(np.stack([np.full_like(c_mask, 255), np.full_like(c_mask, 255), np.full_like(c_mask, 255), c_mask], axis=-1), mode="RGBA").save(env_dir / "clouds.png", format="PNG", compress_level=4)

    warp = fbm3_np(torus * 1.4 + 3.1, octaves=4)
    neb = fbm3_np(torus * 1.8 + warp[..., None] * 1.6, octaves=5)
    end_hdr = np.array([0.04, 0.02, 0.07], dtype=np.float32) + np.power(np.clip(neb, 0.0, 1.0), 2.2)[..., None] * np.array([0.28, 0.11, 0.44], dtype=np.float32) + np.power(np.clip(1.0 - neb, 0.0, 1.0), 3.0)[..., None] * np.array([0.05, 0.18, 0.24], dtype=np.float32)
    end_rgb = tonemap_and_grade(end_hdr)
    Image.fromarray(np.clip(np.rint(np.concatenate([end_rgb, np.ones((cs, cs, 1), dtype=np.float32)], axis=-1) * 255.0), 0, 255).astype(np.uint8), mode="RGBA").save(env_dir / "end_sky.png", format="PNG", compress_level=4)

    ic = 128
    iy, ix = np.meshgrid(np.linspace(1.0, -1.0, ic, dtype=np.float32), np.linspace(-1.0, 1.0, ic, dtype=np.float32), indexing="ij")
    horizon = -0.08
    sky_t = np.clip((iy - horizon) / (1.0 - horizon), 0.0, 1.0)
    sunset_sky = np.array([1.25, 0.48, 0.18], dtype=np.float32) * (1.0 - sky_t[..., None]) ** 2 + np.array([0.12, 0.30, 0.78], dtype=np.float32) * sky_t[..., None] + np.exp(-np.sqrt(ix * ix + (iy - 0.18) ** 2) * 6.0)[..., None] * np.array([2.2, 1.4, 0.6], dtype=np.float32)
    wt = np.clip((horizon - iy) / (1.0 + horizon), 0.01, 1.0)
    fresnel = np.power(1.0 - wt, 3.0)[..., None]
    refl = np.array([1.1, 0.45, 0.18], dtype=np.float32) * np.exp(-np.abs(ix + np.sin(18.0 / wt + ix * 14.0) * 0.04) * 3.8)[..., None]
    ocean_hdr = np.array([0.04, 0.19, 0.36], dtype=np.float32) * (1.0 - fresnel) + (refl + np.array([0.08, 0.14, 0.24], dtype=np.float32)) * (0.35 + 0.65 * fresnel)
    icon_srgb = tonemap_and_grade(np.where((iy >= horizon)[..., None], sunset_sky, ocean_hdr))
    Image.fromarray(np.clip(np.rint(np.concatenate([icon_srgb, np.ones((ic, ic, 1), dtype=np.float32)], axis=-1) * 255.0), 0, 255).astype(np.uint8), mode="RGBA").save(OUT_DIR / "pack_icon.png", format="PNG", compress_level=4)

def build_deferred_pipeline_jsons():
    write_json_nobom(OUT_DIR / "lighting" / "global.json", {
        "format_version": "1.26.0",
        "minecraft:lighting_settings": {
            "description": {"identifier": "mifjpn:overworld_lighting"},
            "directional_lights": {
                "orbital_offset_degrees": SUN_ORBITAL_OFFSET,
                "sun": {
                    "illuminance": {"0.0": 102000.0, "0.23": 16500.0, "0.26": 850.0, "0.5": 0.0, "0.74": 850.0, "0.77": 16500.0, "1.0": 102000.0},
                    "color": {"0.0": [255, 248, 238], "0.22": [255, 168, 96], "0.26": [255, 108, 56], "0.5": [255, 108, 56], "0.74": [255, 114, 64], "0.78": [255, 174, 106], "1.0": [255, 248, 238]}
                },
                "moon": {"illuminance": 0.32, "color": [172, 198, 255]}
            },
            "ambient": {"illuminance": {"0.0": 0.08, "0.25": 0.04, "0.5": 0.022, "0.75": 0.04, "1.0": 0.08}, "color": [156, 188, 245]},
            "emissive": {"desaturation": 0.12}
        }
    })
    write_json_nobom(OUT_DIR / "lighting" / "nether.json", {
        "format_version": "1.26.0",
        "minecraft:lighting_settings": {"description": {"identifier": "mifjpn:nether_lighting"}, "ambient": {"illuminance": 0.14, "color": [214, 92, 54]}, "emissive": {"desaturation": 0.08}}
    })
    write_json_nobom(OUT_DIR / "lighting" / "the_end.json", {
        "format_version": "1.26.0",
        "minecraft:lighting_settings": {"description": {"identifier": "mifjpn:end_lighting"}, "ambient": {"illuminance": 0.09, "color": [152, 118, 204]}, "emissive": {"desaturation": 0.10}}
    })
    write_json_nobom(OUT_DIR / "atmospherics" / "atmospherics.json", {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": "mifjpn:default_atmosphere"},
            "sky_zenith_color": {"0.0": [34, 88, 214], "0.24": [38, 62, 138], "0.5": [8, 13, 28], "0.76": [38, 62, 138], "1.0": [34, 88, 214]},
            "sky_horizon_color": {"0.0": [152, 192, 244], "0.24": [255, 136, 74], "0.5": [18, 28, 52], "0.76": [255, 144, 86], "1.0": [152, 192, 244]},
            "horizon_blend_stops": {"min": -0.08, "start": 0.0, "mie_start": 0.12, "max": 0.62},
            "rayleigh_strength": 1.05, "sun_mie_strength": 1.15, "moon_mie_strength": 0.65, "sun_glare_shape": 8.0
        }
    })
    write_json_nobom(OUT_DIR / "color_grading" / "color_grading.json", {
        "format_version": "1.20.80",
        "minecraft:color_grading_settings": {
            "description": {"identifier": "mifjpn:filmic_grading"},
            "color_grading": {
                "midtones": {"contrast": [1.03, 1.03, 1.03], "gain": [1.0, 1.0, 1.0], "gamma": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "saturation": [1.05, 1.05, 1.05]},
                "highlights": {"highlightsMin": 0.65, "contrast": [0.98, 0.98, 0.98], "gain": [0.99, 0.99, 1.0], "gamma": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "saturation": [0.98, 0.98, 0.98]},
                "shadows": {"shadowsMax": 0.25, "contrast": [1.02, 1.02, 1.04], "gain": [1.0, 1.01, 1.03], "gamma": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "saturation": [1.02, 1.02, 1.04]}
            },
            "tone_mapping": {"operator": "hable"}
        }
    })
    write_json_nobom(OUT_DIR / "point_lights" / "global.json", {
        "format_version": "1.21.40",
        "minecraft:point_light_settings": {
            "colors": {
                "minecraft:torch": TORCH_HEX, "minecraft:wall_torch": TORCH_HEX, "minecraft:lantern": "#FF8E42", "minecraft:campfire": "#FF7A29",
                "minecraft:soul_torch": "#4CE8F5", "minecraft:soul_lantern": "#4CE8F5", "minecraft:soul_campfire": "#4CE8F5",
                "minecraft:glowstone": "#FFBD66", "minecraft:shroomlight": "#FF944D", "minecraft:sea_lantern": "#B8F2E6", "minecraft:end_rod": "#F4ECFF",
                "minecraft:lava": "#FF5E1A", "minecraft:flowing_lava": "#FF5E1A", "minecraft:magma": "#FF4814",
                "minecraft:redstone_torch": "#FF2A1A", "minecraft:lit_redstone_lamp": "#FFA24C", "minecraft:crying_obsidian": "#8A3DFF",
                "minecraft:amethyst_cluster": "#B37BFF", "minecraft:ochre_froglight": "#FFE082", "minecraft:verdant_froglight": "#98F5B1", "minecraft:pearlescent_froglight": "#F5A6E8"
            }
        }
    })
    write_json_nobom(OUT_DIR / "pbr" / "global.json", {
        "format_version": "1.21.40",
        "minecraft:pbr_fallback_settings": {
            "blocks": {"global_metalness_emissive_roughness": [0.0, 0.0, 0.82]},
            "actors": {"global_metalness_emissive_roughness": [0.0, 0.0, 0.78]},
            "items": {"global_metalness_emissive_roughness": [0.0, 0.0, 0.72]},
            "particles": {"global_metalness_emissive_roughness": [0.0, 0.0, 0.85]}
        }
    })
    write_json_nobom(OUT_DIR / "water" / "water.json", {
        "format_version": "1.21.40",
        "minecraft:water_settings": {
            "description": {"identifier": "minecraft:default_water"},
            "particle_concentrations": {"cdom": 0.35, "chlorophyll": 0.22, "suspended_sediment": 0.12},
            "waves": {"enabled": True, "depth": 0.85, "direction_increment": 27.5, "frequency": 1.05, "frequency_scaling": 1.18, "mix": 0.35, "octaves": 12, "pull": 0.28, "sample_width": 0.12, "shape": 1.35, "speed": 1.0, "speed_scaling": 1.06},
            "caustics": {"enabled": True, "frame_length": 0.05, "power": 2, "scale": 1}
        }
    })

    fogs = {
        "default_fog_setting.json": {"id": "mifjpn:fog_default", "air_fog": "#9AC2F4", "water_fog": WATER_HEX, "air_start": 0.72, "air_end": 1.0, "water_dist": 48.0, "air_scatter": [0.008, 0.015, 0.032], "air_absorb": [0.001, 0.001, 0.0005], "henyey_g": 0.72},
        "desert_fog_setting.json": {"id": "mifjpn:fog_desert", "air_fog": "#E6CFA8", "water_fog": "#2C9EE0", "air_start": 0.62, "air_end": 1.0, "water_dist": 54.0, "air_scatter": [0.022, 0.019, 0.014], "air_absorb": [0.002, 0.003, 0.005], "henyey_g": 0.78},
        "snowy_fog_setting.json": {"id": "mifjpn:fog_snowy", "air_fog": "#B8D4F8", "water_fog": "#1E6BB8", "air_start": 0.68, "air_end": 1.0, "water_dist": 44.0, "air_scatter": [0.012, 0.018, 0.034], "air_absorb": [0.001, 0.001, 0.001], "henyey_g": 0.68},
        "nether_fog_setting.json": {"id": "mifjpn:fog_nether", "air_fog": "#591A0E", "water_fog": "#591A0E", "air_start": 0.12, "air_end": 0.72, "water_dist": 20.0, "air_scatter": [0.045, 0.016, 0.008], "air_absorb": [0.008, 0.022, 0.035], "henyey_g": 0.62},
        "the_end_fog_setting.json": {"id": "mifjpn:fog_the_end", "air_fog": "#181026", "water_fog": "#28386E", "air_start": 0.35, "air_end": 0.95, "water_dist": 36.0, "air_scatter": [0.014, 0.009, 0.024], "air_absorb": [0.012, 0.015, 0.008], "henyey_g": 0.55},
    }
    for fname, cfg in fogs.items():
        write_json_nobom(OUT_DIR / "fogs" / fname, {
            "format_version": "1.16.100",
            "minecraft:fog_settings": {
                "description": {"identifier": cfg["id"]},
                "distance": {
                    "air": {"fog_start": cfg["air_start"], "fog_end": cfg["air_end"], "fog_color": cfg["air_fog"], "render_distance_type": "render"},
                    "water": {"fog_start": 0.0, "fog_end": cfg["water_dist"], "fog_color": cfg["water_fog"], "render_distance_type": "fixed"},
                    "weather": {"fog_start": 0.25, "fog_end": 0.82, "fog_color": "#5C6A7D", "render_distance_type": "render"}
                },
                "volumetric": {
                    "density": {"air": {"max_density": 0.018, "zero_density_height": 260.0, "max_density_height": 48.0}, "water": {"max_density": 0.065, "uniform": True}, "weather": {"max_density": 0.045, "zero_density_height": 220.0, "max_density_height": 40.0}},
                    "media_coefficients": {"air": {"scattering": cfg["air_scatter"], "absorption": cfg["air_absorb"]}, "water": {"scattering": [0.006, 0.022, 0.038], "absorption": [0.120, 0.032, 0.012]}},
                    "henyey_greenstein_g": {"air": {"henyey_greenstein_g": cfg["henyey_g"]}, "water": {"henyey_greenstein_g": 0.80}}
                }
            }
        })

    write_json_nobom(OUT_DIR / "biomes_client.json", {
        "biomes": {
            "default": {"water_surface_color": WATER_HEX, "water_surface_transparency": 0.62, "water_fog_color": WATER_HEX, "water_fog_distance": 48, "fog_identifier": "mifjpn:fog_default"},
            "ocean": {"water_surface_color": "#1E7AC7", "water_fog_color": "#134E8A", "water_fog_distance": 56, "fog_identifier": "mifjpn:fog_default"},
            "deep_ocean": {"water_surface_color": "#1864AC", "water_fog_color": "#0E3C6E", "water_fog_distance": 52, "fog_identifier": "mifjpn:fog_default"},
            "warm_ocean": {"water_surface_color": "#2AB8E8", "water_fog_color": "#1E96C8", "water_fog_distance": 64, "fog_identifier": "mifjpn:fog_default"},
            "swampland": {"water_surface_color": "#4C6E58", "water_fog_color": "#354F3E", "water_fog_distance": 24, "fog_identifier": "mifjpn:fog_default"},
            "mangrove_swamp": {"water_surface_color": "#3F6B5E", "water_fog_color": "#2B4D42", "water_fog_distance": 24, "fog_identifier": "mifjpn:fog_default"},
            "desert": {"fog_identifier": "mifjpn:fog_desert"}, "desert_hills": {"fog_identifier": "mifjpn:fog_desert"}, "mesa": {"fog_identifier": "mifjpn:fog_desert"}, "savanna": {"fog_identifier": "mifjpn:fog_desert"},
            "ice_plains": {"fog_identifier": "mifjpn:fog_snowy"}, "cold_taiga": {"fog_identifier": "mifjpn:fog_snowy"}, "frozen_ocean": {"water_surface_color": "#22589C", "fog_identifier": "mifjpn:fog_snowy"},
            "hell": {"fog_identifier": "mifjpn:fog_nether"}, "crimson_forest": {"fog_identifier": "mifjpn:fog_nether"}, "warped_forest": {"fog_identifier": "mifjpn:fog_nether"}, "soulsand_valley": {"fog_identifier": "mifjpn:fog_nether"}, "basalt_deltas": {"fog_identifier": "mifjpn:fog_nether"},
            "the_end": {"fog_identifier": "mifjpn:fog_the_end"}
        }
    })

def main():
    t0 = time.perf_counter()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    build_procedural_environment()
    build_deferred_pipeline_jsons()
    write_json_nobom(OUT_DIR / "manifest.json", {
        "format_version": 2,
        "header": {
            "name": "Mifjpn-PT Shader (Bedrock Edition)",
            "description": "Analytical Chapman Sky + Open-Toe Filmic + Beer-Lambert Water + Deferred PBR Lighting (MIT)",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.pt.bedrock.shader.header.v1")),
            "version": [1, 0, 0],
            "min_engine_version": [1, 26, 0]
        },
        "modules": [{"type": "resources", "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.pt.bedrock.shader.module.v1")), "version": [1, 0, 0]}],
        "capabilities": ["pbr"]
    })

    if MCPACK_PATH.exists():
        MCPACK_PATH.unlink()
    with zipfile.ZipFile(MCPACK_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(OUT_DIR).as_posix())

    print(f"[OK] Unpacked tree: {OUT_DIR.name}/ + Packaged: {MCPACK_PATH.name} ({MCPACK_PATH.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t0:.2f}s")

if __name__ == "__main__":
    main()
