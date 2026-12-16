"""
Pack / unpack the data bundle: everything the code reads that is not in git.

The bundle is a single zip whose paths mirror the repo layout (Data/, Res/,
logs/, plots/), so unpacking it into the repo root is all that is needed for
the scripts and notebooks to find their inputs, the precomputed graph/kernel
caches (which take a long time to rebuild), and the saved posterior draws.

    python bundle.py pack --src /path/to/old/checkout --out pharmacyalloc_bundle.zip
    python bundle.py unpack pharmacyalloc_bundle.zip
    python bundle.py check

The patient data are confidential: keep the zip off public storage.
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile

REPO = os.path.dirname(os.path.abspath(__file__))

# Paths (files or directories) relative to the repo root.
MANIFEST = {
    'raw data': [
        'Data/data_table.csv',
        'Data/drug_mapping_table.csv',
        'Data/drug_condition_atc_table.csv',
    ],
    'precomputed (slow to rebuild)': [
        'Data/patient_order.npy',               # presort.py
        'Data/condition_order.npy',
        'Data/condition_kernel_matrix.npz',     # precompute_kernels.py
        'Data/condition_knn_distances.npz',     # precompute_knn_distances.py
        'Data/patient_knn_distances.npz',
        'Data/cached',                          # preload_data.py / dataloader.py, bym2 scaling tables
    ],
    'real-data fit': [
        'Res/bym2_20260826_133525_continued_2h',        # draws used in the paper
        'Res/bym2_20260826_014451_warmstart_fixedprior',  # its warm start (rerun_bym2_warmstart.py)
        'Res/paper_tables',                             # paper_results.py
        'logs/bym2_warmstart_fixedprior.log',
        'logs/bym2_continued_2h.log',
        'logs/bym2_continued_2h_retry.log',
    ],
    'simulation results': [
        'Res/knn_k_sweep',
        'Res/knn_k_sweep_v2',
        'Res/epsilon_drug_sweep',
    ],
    'paper figures': [f'plots/{name}.pdf' for name in [
        'eda_ahat_tile_100patients',
        'eda_empirical_condition_logit_frequency',
        'drug_binary_matrix_vs_lambda_heatmap',
        'lambda_true_vs_estimated_hist2d',
        'bym_vs_indep_precision',
        'paper_fig_graph_sensitivity_both_graphs',
        'paper_fig_graph_sensitivity_vs_reference',
        'bym_delta_parameters_plot',
        'bym_interaction_patient_direction_cosine_hist',
        'bym_interaction_example_patient_profiles',
        'eps_drug_sweep_vs_reference',
        'eps_drug_sweep_summary',
    ]],
}

# Binary arrays barely compress; storing them keeps pack/unpack fast.
STORED_EXT = ('.npy', '.npz', '.pkl', '.pdf', '.png')
SKIP_NAMES = ('.DS_Store',)


def expand(root):
    """All files under the manifest entries, relative to root."""
    files, missing = [], []
    for entries in MANIFEST.values():
        for rel in entries:
            path = os.path.join(root, rel)
            if os.path.isfile(path):
                files.append(rel)
            elif os.path.isdir(path):
                for dirpath, _, names in os.walk(path):
                    for n in sorted(names):
                        if n not in SKIP_NAMES:
                            files.append(os.path.relpath(os.path.join(dirpath, n), root))
            else:
                missing.append(rel)
    return sorted(set(files)), missing


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def pack(src, out):
    files, missing = expand(src)
    if missing:
        sys.exit('Missing from source, not packing:\n  ' + '\n  '.join(missing))
    total = sum(os.path.getsize(os.path.join(src, f)) for f in files)
    print(f'Packing {len(files)} files ({total / 1e9:.2f} GB) from {src} into {out}')
    index = {}
    with zipfile.ZipFile(out, 'w', allowZip64=True) as zf:
        for n, rel in enumerate(files, 1):
            path = os.path.join(src, rel)
            index[rel] = {'bytes': os.path.getsize(path), 'sha256': sha256(path)}
            method = zipfile.ZIP_STORED if rel.endswith(STORED_EXT) else zipfile.ZIP_DEFLATED
            zf.write(path, rel, compress_type=method)
            print(f'  [{n}/{len(files)}] {rel}')
        zf.writestr('BUNDLE_MANIFEST.json', json.dumps(index, indent=1))
    print(f'Done: {os.path.getsize(out) / 1e9:.2f} GB')


def unpack(zip_path, force=False):
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n != 'BUNDLE_MANIFEST.json']
        existing = [n for n in names if os.path.exists(os.path.join(REPO, n))]
        if existing and not force:
            sys.exit(f'{len(existing)} files already exist (e.g. {existing[0]}); use --force to overwrite.')
        print(f'Extracting {len(names)} files into {REPO}')
        zf.extractall(REPO, members=names + ['BUNDLE_MANIFEST.json'])
    check(verify_hashes=True)


def check(verify_hashes=False):
    """Report whether every bundle file is present in the repo (optionally verify checksums)."""
    manifest_path = os.path.join(REPO, 'BUNDLE_MANIFEST.json')
    if os.path.exists(manifest_path):
        index = json.load(open(manifest_path))
        expected, missing = list(index), [f for f in index if not os.path.exists(os.path.join(REPO, f))]
    else:
        index = None
        expected, missing = expand(REPO)
    if missing:
        print(f'{len(missing)} missing:\n  ' + '\n  '.join(missing))
    bad = []
    if verify_hashes and index:
        bad = [f for f in expected if f not in missing and sha256(os.path.join(REPO, f)) != index[f]['sha256']]
        if bad:
            print(f'{len(bad)} with wrong checksum:\n  ' + '\n  '.join(bad))
    if not missing and not bad:
        print(f'Bundle complete: {len(expected)} files present' + (' and verified.' if verify_hashes and index else '.'))
    return not missing and not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--src', default=REPO, help='checkout that holds Data/, Res/, logs/, plots/')
    p.add_argument('--out', default='pharmacyalloc_bundle.zip')
    u = sub.add_parser('unpack')
    u.add_argument('zip')
    u.add_argument('--force', action='store_true')
    c = sub.add_parser('check')
    c.add_argument('--verify', action='store_true', help='also verify checksums')
    args = ap.parse_args()
    if args.cmd == 'pack':
        pack(os.path.abspath(args.src), args.out)
    elif args.cmd == 'unpack':
        unpack(args.zip, args.force)
    else:
        sys.exit(0 if check(args.verify) else 1)
