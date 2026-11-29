"""Generate and build markerized animated pelvis-leg scenes."""
import argparse
import os
import sys
from pathlib import Path

from run_knee_bend import find_blender, run

ROOT = Path(__file__).resolve().parent
PELVIS_DIR = ROOT / 'output' / 'pelvis'
STYLE_PRESETS = {
    'mikneesota': ROOT / 'marker_tracking' / 'presets' / 'mikneesota_marker_styles.json',
    'aruco': ROOT / 'marker_tracking' / 'presets' / 'aruco_mikneesota_styles.json',
}
ARUCO_TEXTURE_DIR = ROOT / 'marker_tracking' / 'presets' / 'textures'
ARUCO_TEXTURES = [ARUCO_TEXTURE_DIR / f'aruco_4x4_50_{marker_id:02d}.png'
                  for marker_id in range(30)]


def model_cases(gender, side):
    """Return the requested cases in the same order as the source pipeline."""
    genders = ('male', 'female') if gender == 'all' else (gender,)
    sides = ('right', 'left') if gender == 'all' else (side,)
    return [(model_gender, model_side) for model_gender in genders for model_side in sides]


def output_dir_for(style):
    return PELVIS_DIR / 'aruco' if style == 'aruco' else PELVIS_DIR


def paths_for(style, gender, side):
    """Return the source, generated marker, Blender scene, and take paths."""
    output_dir = output_dir_for(style)
    stem = f'{gender}_{side}'
    return {
        'source': PELVIS_DIR / f'pelvis_leg_anim_{stem}.npz',
        'layout': output_dir / f'mikneesota_layout_{stem}.json',
        'geometry': output_dir / f'markers_mikneesota_{stem}.npz',
        'blend': output_dir / f'pelvis_leg_{stem}_{style}.blend',
        'take': output_dir / 'takes' / stem,
    }


def _preflight(style, cases, render, force):
    missing_sources = [paths_for(style, gender, side)['source']
                       for gender, side in (('male', 'right'), ('male', 'left'),
                                            ('female', 'right'), ('female', 'left'))
                       if not paths_for(style, gender, side)['source'].is_file()]
    if missing_sources:
        missing = ', '.join(str(path.relative_to(ROOT)) for path in missing_sources)
        sys.exit(f'missing pelvis-leg exports: {missing}; run `python run_pelvis_leg.py all` first')

    expected = []
    for gender, side in (('male', 'right'), ('male', 'left'), ('female', 'right'), ('female', 'left')):
        paths = paths_for(style, gender, side)
        expected.extend((paths['layout'], paths['geometry']))
    for gender, side in cases:
        paths = paths_for(style, gender, side)
        expected.append(paths['blend'])
        if render:
            expected.extend((paths['take'] / 'camera.json', paths['take'] / 'ground_truth.csv',
                             paths['take'] / 'rgb' / 'frame_0000.png'))

    if not force:
        existing = [path for path in expected if path.exists()]
        if existing:
            sys.exit(f'{existing[0].relative_to(ROOT)} already exists; pass --force to overwrite generated outputs')


def _ensure_aruco_textures(force):
    missing = [path for path in ARUCO_TEXTURES if not path.is_file()]
    if not missing:
        return

    existing = [path for path in ARUCO_TEXTURES if path.is_file()]
    if existing and not force:
        sys.exit('ArUco texture set is incomplete; run `python scripts/generate_aruco_textures.py --force` to recreate it')

    command = [sys.executable, os.path.join('scripts', 'generate_aruco_textures.py')]
    if existing:
        command.append('--force')
    run('generate ArUco texture set', command)


def main():
    parser = argparse.ArgumentParser(
        description='Generate marker geometry and build separate animated pelvis-leg Blender scenes.'
    )
    parser.add_argument('style', choices=('mikneesota', 'aruco'),
                        help='MiKneeSoTA placeholder appearance or square ArUco patterns')
    parser.add_argument('gender', choices=('male', 'female', 'all'))
    parser.add_argument('side', nargs='?', choices=('right', 'left'), default='right',
                        help='side for a single-gender run (default: right)')
    parser.add_argument('--render', action='store_true',
                        help='render each built scene and export camera-space ground truth')
    parser.add_argument('--force', action='store_true',
                        help='overwrite generated layouts, geometry, scenes, and take files')
    args = parser.parse_args()

    cases = model_cases(args.gender, args.side)
    _preflight(args.style, cases, args.render, args.force)
    blender = find_blender()
    if args.style == 'aruco':
        _ensure_aruco_textures(args.force)

    output_dir = output_dir_for(args.style)
    generator_command = [
        sys.executable,
        os.path.join('scripts', 'generate_mikneesota_markers.py'),
        '--input-dir', str(PELVIS_DIR),
        '--output-dir', str(output_dir),
        '--style-preset', str(STYLE_PRESETS[args.style]),
    ]
    if args.force:
        generator_command.append('--force')
    run(f'generate {args.style} marker geometry for all four models', generator_command)

    for gender, side in cases:
        paths = paths_for(args.style, gender, side)
        build_command = [
            blender, '-b', '--python', os.path.join('scripts', 'blender_import_pelvis_leg.py'), '--',
            str(paths['source']), str(paths['blend']), '--marker-geometry', str(paths['geometry']),
        ]
        if args.force:
            build_command.append('--force')
        run(f'build {gender} {side} {args.style} marker scene', build_command)

        if args.render:
            render_command = [
                blender, '-b', str(paths['blend']), '--python',
                os.path.join('marker_tracking', 'blender', 'export_take.py'), '--',
                '--output-dir', str(paths['take']),
            ]
            if args.force:
                render_command.append('--force')
            run(f'render {gender} {side} {args.style} take', render_command)

    print(f'\nDone: {len(cases)} {args.style} marker scene(s) in {output_dir.relative_to(ROOT)}')


if __name__ == '__main__':
    main()