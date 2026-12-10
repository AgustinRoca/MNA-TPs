% N equispaced points of the periodic interval (s, f]: s + (f-s)/N, ..., f

function X = CropInterval(s, f, N)

X = linspace(s + (f - s)/N, f, N)';

end
