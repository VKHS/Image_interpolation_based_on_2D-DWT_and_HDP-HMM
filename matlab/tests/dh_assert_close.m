function dh_assert_close(actual, expected, tol, name)
%DH_ASSERT_CLOSE Assert max |actual - expected| <= tol * max(1, max|expected|).
if nargin < 4, name = 'value'; end
a = double(actual);
e = double(expected);
if ~isequal(size(squeeze(a)), size(squeeze(e))) && numel(a) == numel(e)
    a = reshape(a, size(e));
end
if numel(a) ~= numel(e)
    error('dh_assert_close:size', '%s: size %s vs expected %s', name, mat2str(size(a)), mat2str(size(e)));
end
a = a(:);
e = e(:);
nan_a = isnan(a);
nan_e = isnan(e);
if any(nan_a ~= nan_e)
    error('dh_assert_close:nan', '%s: NaN pattern differs', name);
end
scale = max(1, max(abs(e(~nan_e))));
if isempty(scale), scale = 1; end
err = max(abs(a(~nan_a) - e(~nan_e)));
if isempty(err), err = 0; end
if err > tol * scale
    error('dh_assert_close:value', '%s: max error %.3g > tol %.3g', name, err, tol * scale);
end
end
