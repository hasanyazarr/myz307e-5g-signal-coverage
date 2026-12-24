function fold = make_folds(xy, scheme, k, seed)
%MAKE_FOLDS Extra fold assignments for the k sensitivity experiments.
%
%   Returns a fold id (1..k) per square. "random" shuffles the squares,
%   "spatial" cuts the map into k regions with k-means on xy (metres).
%   The main results never use this; they use the fixed fold file.

arguments
    xy (:,2) double
    scheme (1,1) string {mustBeMember(scheme, ["random", "spatial"])}
    k (1,1) double
    seed (1,1) double
end

rng(seed, 'twister');
n = size(xy, 1);
if scheme == "random"
    fold = zeros(n, 1);
    fold(randperm(n)) = mod(0:n-1, k) + 1;
else
    fold = kmeans(xy, k, 'MaxIter', 1000);
end
end
