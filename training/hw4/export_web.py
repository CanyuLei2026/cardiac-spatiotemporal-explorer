"""Export frozen HW4 checkpoints, a compact test case, and auditable UI examples.
Run at repository root: python -m training.hw4.export_web --run-dir RUN --output WEB
No training or model selection is performed here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from training.data import load_mat_case
from training.hw4.models import ActivationClassifier


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root, out = args.run_dir, args.output
    config = json.loads((root/'config.json').read_text())
    source = Path(config['dataDir'])/'case_0006.mat'
    case = load_mat_case(source)
    ids = np.sort(np.random.default_rng(7400).choice(len(case.points), 2000, replace=False))
    directory = out/'data/case_0006'
    directory.mkdir(parents=True, exist_ok=True)
    points, signals = case.points[ids], case.signals[ids]
    points.astype('<f4').tofile(directory/'points.f32')
    signals.astype('<f4').tofile(directory/'signals.f32')
    ids.astype('<u4').tofile(directory/'original_indices.u32')
    fields = ['componentID', 'pointType_myo', 'surfaceRegion_myo']
    try:
        labels = loadmat(source, variable_names=fields)
    except NotImplementedError:
        import h5py
        with h5py.File(source) as handle:
            labels = {key: handle[key][:] for key in fields}
    unique = {}
    for key, filename, meta in zip(fields, ['components.i16','point_types.i16','regions.i16'], ['components','pointTypes','regions']):
        values = np.asarray(labels[key]).reshape(-1)[ids].astype('<i2')
        values.tofile(directory/filename)
        unique[meta] = np.unique(values).tolist()
    write(directory/'metadata.json', dict(caseId='case_0006', pointCount=len(ids), originalPointCount=len(case.points), timeCount=len(case.time), time=case.time.tolist(), coordinateMin=points.min(0).tolist(), coordinateMax=points.max(0).tolist(), signalMin=float(signals.min()), signalMax=float(signals.max()), signalLayout='point-major', coordinateLayout='xyz-interleaved', sampleSeed=7400, **unique))
    norm = np.load(root/'normalization.npz')
    report = dict(comparison=json.loads((root/'test/comparison.json').read_text()), data=json.loads((root/'test/data_summary.json').read_text()), config=config, histories={}, details={}, note='Single-seed exploratory comparison. Case 0006 was first held out for initial evaluation; follow-up changes were selected on validation, but its initial test results had already been seen.')
    examples = {}
    fixtures = []
    for public_id, name in [('cnn','cnn_dilated_position'), ('mlp','mlp')]:
        path = root/name/'best_model.pt'
        saved = torch.load(path, map_location='cpu', weights_only=False)
        model = ActivationClassifier(name).eval()
        model.load_state_dict(saved['modelState'])
        state = {key: value.tolist() for key,value in model.state_dict().items()}
        write(out/f'model/hw4_{public_id}.json', dict(id=public_id, name=name, format='hw4-gated-v1', weights=state, bestEpoch=saved['bestEpoch'], checkpointSHA256=hashlib.sha256(path.read_bytes()).hexdigest(), input=dict(historyFrames=40,horizonFrames=20,featureMean=norm['mean'].tolist(),featureStd=norm['std'].tolist())))
        report['histories'][public_id] = json.loads((root/name/'history.json').read_text())
        report['details'][public_id] = json.loads((root/'test'/f'{name}_metrics.json').read_text())
        predictions = np.load(root/'test'/f'{name}_predictions.npz')
        keep = np.isin(predictions['pointIndex'], ids)
        point, frame, label, prob = [predictions[k][keep] for k in ['pointIndex','frame','label','probability']]
        examples[public_id] = {}
        for kind, mask in [('truePositive',(label==1)&(prob>=.5)), ('falsePositive',(label==0)&(prob>=.5)), ('falseNegative',(label==1)&(prob<.5)), ('trueNegative',(label==0)&(prob<.5))]:
            examples[public_id][kind] = [dict(pointIndex=int(np.searchsorted(ids, point[i])),originalPointIndex=int(point[i]),frame=int(frame[i]),label=int(label[i]),probability=float(prob[i])) for i in np.flatnonzero(mask)[:6]]
        checks = [item for group in examples[public_id].values() for item in group]
        for item in checks:
            p, f = item['pointIndex'], item['frame']
            x = np.r_[signals[p,f-39:f+1],points[p],np.float32(f/(len(case.time)-1))].astype(np.float32)
            normalized = (x-norm['mean'])/norm['std']
            with torch.no_grad():
                expected = model(torch.from_numpy(normalized[None])).softmax(1)[0,1].item()
            assert abs(expected-item['probability']) < 2e-5
            fixtures.append(dict(model=public_id, features=x.tolist(), probability=expected, pointIndex=p, frame=f))
    write(directory/'examples.json', examples)
    write(out/'model/hw4_report.json', report)
    write(out/'model/hw4_parity.json', fixtures)
    print('Exported', len(ids), 'points;', len(fixtures), 'parity fixtures;', out)

if __name__ == '__main__':
    main()
