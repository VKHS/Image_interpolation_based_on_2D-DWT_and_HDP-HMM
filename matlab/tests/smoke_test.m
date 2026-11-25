function smoke_test()
%SMOKE_TEST End-to-end run on the bundled images (tiny budget): train, interpolate, save/load.
pairs = dh_datasets('gallery', {'camera', 'brick'}, 4, 64, 3);
model = dh_train(pairs, dh_config('fast'));
hr = dh_datasets('load', 'coins');
hr = hr(1:96, 1:128);
lr = dh_image_utils('degrade', hr);
y = dh_image_utils('uint8range', dh_interpolate(model, lr));
assert(isequal(size(y), size(hr)), 'output size');
assert(all(isfinite(y(:))) && min(y(:)) >= 0 && max(y(:)) <= 255, 'output range');
p_bic = dh_psnr(hr, dh_image_utils('uint8range', dh_baseline('bicubic', lr)));
p = dh_psnr(hr, y);
assert(p > p_bic - 0.5, sprintf('PSNR %.2f vs bicubic %.2f', p, p_bic));
f = [tempname '.mat'];
dh_save_model(model, f);
m2 = dh_load_model(f);
dh_assert_close(dh_interpolate(m2, lr), dh_interpolate(model, lr), 1e-9, 'save/load round trip');
delete(f);
fprintf('      smoke: PSNR %.2f dB (bicubic %.2f dB), trained in %.1f s\n', p, p_bic, model.train_seconds);
end
