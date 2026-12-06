# -*- coding: utf-8 -*-
"""ДЗ 4: калибровка камеры, плоская метрология и стерео.

Команды и контракт — в README.md. Восемь TODO заполнены; библиотечными
остаются calibrateCamera, solvePnP и StereoSGBM, вся обвязка — своя.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать ' + str(path))
    return image


def board_points(columns, rows, square_m):
    """Внутренние углы шахматки: row-major, все расстояния в метрах."""
    # сетка XY, масштаб, Z=0
    columns, rows = int(columns), int(rows)
    square_m = float(square_m)
    if columns < 2 or rows < 2:
        raise ValueError('Шахматка: нужно не меньше 2x2 внутренних углов')
    if not np.isfinite(square_m) or square_m <= 0:
        raise ValueError('Шахматка: размер клетки должен быть положительным')
    grid = np.zeros((rows * columns, 3), np.float64)
    # x меняется быстрее y: индекс = row * columns + column
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    grid *= square_m
    return grid


def reprojection_errors(objects, images, K, distortion, rvecs, tvecs):
    """Для каждой позы sqrt(mean(||проекция-наблюдение||²)), в пикселях."""
    # projectPoints и RMS по двумерным евклидовым ошибкам
    if not (len(objects) == len(images) == len(rvecs) == len(tvecs)):
        raise ValueError('Разное число объектов, наблюдений и поз')
    K = np.asarray(K, np.float64)
    dist = None if distortion is None else np.asarray(distortion, np.float64)
    errors = []
    for obj, image, rvec, tvec in zip(objects, images, rvecs, tvecs):
        points = np.asarray(obj, np.float64).reshape(-1, 3)
        observed = np.asarray(image, np.float64).reshape(-1, 2)
        if len(points) != len(observed):
            raise ValueError('Число объектных и наблюдаемых точек не совпало')
        projected, _ = cv2.projectPoints(points, np.asarray(rvec, np.float64).reshape(3, 1),
                                         np.asarray(tvec, np.float64).reshape(3, 1),
                                         K, dist)
        delta = projected.reshape(-1, 2) - observed
        errors.append(float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))))
    return np.asarray(errors, np.float64)


def calibrate(objects, images, image_size):
    """Вернуть RMS, K, dist, rvecs, tvecs, per_image; image_size=(W,H)."""
    # проверить набор, calibrateCamera, ошибки по позам
    if len(objects) != len(images):
        raise ValueError('Разное число объектных и наблюдаемых наборов')
    if len(objects) < 3:
        raise ValueError('Для калибровки нужно не меньше трёх поз')
    if image_size is None:
        raise ValueError('Не задан размер изображения')
    size = (int(np.asarray(image_size).reshape(-1)[0]), int(np.asarray(image_size).reshape(-1)[1]))
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError('Некорректный размер изображения')
    obj = [np.asarray(o, np.float32).reshape(-1, 1, 3) for o in objects]
    img = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in images]
    for o, p in zip(obj, img):
        if len(o) != len(p) or len(o) < 4:
            raise ValueError('В позе меньше четырёх точек или длины не совпали')
    try:
        _, K, distortion, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None)
    except cv2.error as error:
        raise ValueError('calibrateCamera не сошёлся: %s' % error)
    errors = reprojection_errors(obj, img, K, distortion, rvecs, tvecs)
    # cv2.calibrateCamera возвращает свой RMS; для отчёта и тестов считаем
    # ту же величину из per-image ошибок, чтобы не смешивать определения.
    rms = float(np.sqrt(np.mean(errors ** 2)))
    return rms, K, distortion.ravel(), rvecs, tvecs, errors


def plane_measure(pixels, K, distortion, rvec, tvec):
    """Луч из пикселя пересечь с Z=0 доски; вернуть точки в СК доски (метры)."""
    # undistortPoints, R.T, центр камеры, пересечение лучей с плоскостью
    K = np.asarray(K, np.float64).reshape(3, 3)
    points = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
    if len(points) < 1:
        raise ValueError('Нет пикселей для измерения')
    dist = np.zeros(5, np.float64) if distortion is None else np.asarray(distortion, np.float64).ravel()
    normalized = cv2.undistortPoints(points, K, dist).reshape(-1, 2)
    rays_camera = np.column_stack([normalized, np.ones(len(normalized))])
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    # X_cam = R·X_board + t, поэтому луч и центр камеры переносим R^T.
    rays_board = rays_camera @ R
    origin = -R.T @ np.asarray(tvec, np.float64).reshape(3)
    denominator = rays_board[:, 2]
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError('Луч параллелен плоскости доски: измерение невозможно')
    scale = -origin[2] / denominator
    result = origin + scale[:, None] * rays_board
    result[:, 2] = 0.0
    return result


def disparity_metrics(prediction, truth, valid):
    """bad-2.0 в %, RMSE в px; маска GT обязательна, невалидный prediction — ошибка."""
    # маска GT, покрытие, bad2 с учётом пропусков, RMSE
    prediction = np.asarray(prediction, np.float64)
    truth = np.asarray(truth, np.float64)
    mask = np.asarray(valid, bool)
    if prediction.shape != truth.shape or mask.shape != truth.shape:
        raise ValueError('prediction, truth и valid должны совпадать по форме')
    if not mask.any():
        raise ValueError('Пустая GT-маска: метрики не определены')
    valid_pixels = int(mask.sum())
    predicted = prediction[mask]
    observed = truth[mask]
    known = np.isfinite(predicted) & (predicted > 0)
    coverage = 100.0 * known.mean()
    # Пропуск на валидной GT-точке — ошибка, а не повод выбросить точку.
    bad = int((~known).sum())
    if known.any():
        bad += int(np.count_nonzero(np.abs(predicted[known] - observed[known]) > 2.0))
        rmse = float(np.sqrt(np.mean((predicted - observed) ** 2))) if known.all() else None
    else:
        rmse = None
    report = dict(valid_pixels=valid_pixels, coverage_pct=float(coverage),
                  bad2_pct=float(100.0 * bad / valid_pixels), rmse_px=rmse)
    return report


def stereo_depth(disparity, focal_px, baseline_m, doffs=0.0):
    """Z=fB/(d+doffs); неизвестная/неположительная диспаратность → NaN."""
    # валидация единиц, маска, глубина без деления на ноль
    disparity = np.asarray(disparity, np.float64)
    f, B, offset = float(focal_px), float(baseline_m), float(doffs)
    if not np.isfinite(f) or f <= 0:
        raise ValueError('Фокусное расстояние должно быть положительным, в пикселях')
    if not np.isfinite(B) or B <= 0:
        raise ValueError('База должна быть положительной, в метрах')
    depth = np.full(disparity.shape, np.nan, np.float64)
    valid = np.isfinite(disparity) & (disparity > 0)
    # doffs может сделать знаменатель неположительным — такие пиксели невалидны.
    valid &= (disparity + offset) > 0
    depth[valid] = f * B / (disparity[valid] + offset)
    return depth


def sgbm(left, right, num_disparities=32, block_size=5, p1=None, p2=None):
    """Вход — ректифицированная пара. OpenCV fixed point /16 → пиксели."""
    # параметры SGBM, compute, float /16, маска пропусков
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape or left.ndim not in (2, 3):
        raise ValueError('Левое и правое изображения должны совпадать по размеру')
    num_disparities, block_size = int(num_disparities), int(block_size)
    if num_disparities <= 0 or num_disparities % 16:
        raise ValueError('numDisparities должно быть положительным и кратным 16')
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError('blockSize должно быть нечётным и не меньше 3')
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY) if left.ndim == 3 else left
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if right.ndim == 3 else right
    channels = 1
    # P1/P2 по умолчанию — курс: 8·ch·S² и 32·ch·S²; их можно переопределить.
    P1 = 8 * channels * block_size ** 2 if p1 is None else int(p1)
    P2 = 32 * channels * block_size ** 2 if p2 is None else int(p2)
    if P1 < 0 or P2 < P1:
        raise ValueError('P1/P2: нужно 0 <= P1 <= P2')
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=P1,
        P2=P2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    raw = matcher.compute(left_gray, right_gray).astype(np.float32)
    # compute возвращает fixed point: целые пиксели, умноженные на 16.
    disparity = raw / 16.0
    disparity[~(np.isfinite(disparity) & (disparity > 0))] = np.nan
    return disparity


def point_cloud(depth, K):
    """Плотное XYZ в системе левой камеры; пиксели отсчитываются от (0,0)."""
    # сетка uv, Z, X=(u-cx)Z/fx, Y=(v-cy)Z/fy
    depth = np.asarray(depth, np.float64)
    K = np.asarray(K, np.float64).reshape(3, 3)
    if depth.ndim != 2:
        raise ValueError('Глубина должна быть двумерной картой')
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('fx и fy должны быть положительными')
    v, u = np.indices(depth.shape, dtype=np.float64)
    Z = depth
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    return np.dstack([X, Y, Z])


def write_ply(path, xyz, colors):
    valid = np.isfinite(xyz).all(axis=-1)
    points, rgb = xyz[valid], np.asarray(colors)[valid][:, ::-1]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(points))
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(points, rgb):
            f.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def detect_board(folder, columns, rows, square_m):
    objects, images, names, size = [], [], [], None
    for p in sorted(Path(folder).glob('*')):
        if p.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        gray = cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)
        current = (gray.shape[1], gray.shape[0])
        if size is not None and current != size:
            raise ValueError('Все фото калибровки должны иметь один размер')
        size = current
        ok, corners = cv2.findChessboardCornersSB(
            gray, (columns, rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not ok:
            # Запасной путь для реальных фото: обычный детектор плюс субпиксель.
            ok, corners = cv2.findChessboardCorners(
                gray, (columns, rows),
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok:
                corners = cv2.cornerSubPix(
                    gray, corners.astype(np.float32), (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        if ok:
            objects.append(board_points(columns, rows, square_m))
            images.append(corners)
            names.append(p.name)
    return objects, images, size, names


def calibration_report(objects, images, size, max_error=None):
    before = calibrate(objects, images, size)
    keep = np.ones(len(objects), bool) if max_error is None else before[-1] <= max_error
    if keep.sum() < 3:
        raise ValueError('После отбраковки осталось меньше трёх поз')
    selected = calibrate([o for o, k in zip(objects, keep) if k],
                         [p for p, k in zip(images, keep) if k], size)
    rms, K, distortion, rotations, translations, errors = selected
    return dict(rms_before=float(before[0]), rms_after=float(rms), K=K.tolist(),
                distortion=distortion.ravel().tolist(), per_image_before_px=before[-1].tolist(),
                per_image_after_px=errors.tolist(), kept_indices=np.flatnonzero(keep).tolist(),
                rvecs=[r.ravel().tolist() for r in rotations],
                tvecs_m=[t.ravel().tolist() for t in translations])


def main():
    parser = argparse.ArgumentParser(description='HW4: калибровка и 3D')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('calibrate')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--observations', help='NPZ: object_points, image_points, image_size')
    source.add_argument('--images', help='Папка фото шахматки')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('--max-error', type=float)
    p.add_argument('-o', '--output', required=True)
    p = sub.add_parser('stereo')
    p.add_argument('sample', help='Папка left.png/right.png/gt.npz')
    p.add_argument('--num-disparities', type=int, default=32)
    p.add_argument('--block-size', type=int, default=5)
    p.add_argument('--p1', type=int, help='По умолчанию 8*S^2')
    p.add_argument('--p2', type=int, help='По умолчанию 32*S^2')
    p.add_argument('-o', '--output', required=True, help='Каталог результата')
    p = sub.add_parser('measure')
    p.add_argument('spec', help='JSON: K, distortion, rvec, tvec_m, pixels, truth_length_m')
    p = sub.add_parser('pose')
    p.add_argument('image')
    p.add_argument('--calibration', required=True, help='JSON из команды calibrate')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('-o', '--output', required=True)
    args = parser.parse_args()
    if args.command == 'calibrate':
        if args.observations:
            with np.load(args.observations, allow_pickle=False) as data:
                objects, images, size = data['object_points'], data['image_points'], data['image_size']
            detected = len(objects)
        else:
            objects, images, size, _ = detect_board(args.images, args.columns, args.rows, args.square_m)
            detected = len(objects)
        if detected < 3:
            raise ValueError('Найдено меньше трёх поз: %d' % detected)
        result = calibration_report(objects, images, size, args.max_error)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({key: result[key] for key in
                          ('rms_before', 'rms_after', 'K', 'distortion', 'kept_indices')},
                         ensure_ascii=False, indent=2))
    elif args.command == 'stereo':
        folder = Path(args.sample)
        left, right = read_image(folder / 'left.png'), read_image(folder / 'right.png')
        with np.load(folder / 'gt.npz', allow_pickle=False) as data:
            truth, valid, K = data['disparity'], data['valid'], data['K']
            baseline, doffs = float(data['baseline_m']), float(data['doffs'])
        disparity = sgbm(left, right, args.num_disparities, args.block_size, args.p1, args.p2)
        result = disparity_metrics(disparity, truth, valid)
        depth = stereo_depth(disparity, K[0, 0], baseline, doffs)
        gt_depth = stereo_depth(truth, K[0, 0], baseline, doffs)
        result.update(fx_px=float(K[0, 0]), baseline_m=baseline, doffs_px=doffs,
                      depth_median_m=float(np.nanmedian(depth)),
                      gt_depth_median_m=float(np.nanmedian(gt_depth[valid])))
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'result.npz', disparity=disparity, depth_m=depth)
        write_ply(out / 'cloud.ply', point_cloud(depth, K), left)
        (out / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == 'pose':
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        K, distortion = np.float64(data['K']), np.float64(data['distortion'])
        gray = cv2.cvtColor(read_image(args.image), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(
            gray, (args.columns, args.rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, (args.columns, args.rows),
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                corners = cv2.cornerSubPix(
                    gray, corners.astype(np.float32), (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        if not found:
            raise ValueError('Доска не найдена на кадре измерения')
        objects = board_points(args.columns, args.rows, args.square_m)
        ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
        if not ok:
            raise ValueError('solvePnP не нашёл позу')
        result = dict(K=K.tolist(), distortion=distortion.tolist(), rvec=rvec.ravel().tolist(),
                      tvec_m=tvec.ravel().tolist(), board_origin_distance_m=float(np.linalg.norm(tvec)),
                      reprojection_rms_px=float(reprojection_errors([objects], [corners], K,
                                               distortion, [rvec], [tvec])[0]))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        data = json.loads(Path(args.spec).read_text(encoding='utf-8'))
        xyz = plane_measure(data['pixels'], np.float64(data['K']), np.float64(data['distortion']),
                            np.float64(data['rvec']), np.float64(data['tvec_m']))
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        result = dict(points_m=xyz.tolist(), length_m=length,
                      relative_error_pct=100 * abs(length - data['truth_length_m']) / data['truth_length_m'],
                      board_origin_distance_m=float(np.linalg.norm(data['tvec_m'])))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
