% Error of an integrator against itself with half the step, for the steps
% h, 2h, ..., steps*h (100 steps by default). The error is the largest difference
% between the two solutions at the last time both reach (about t = 10).
% Writes the steps and the errors to myFile.txt (two rows) and returns the errors.

function errors = ComparisonMain(steps)

  if nargin < 1
    steps = 100;
  end

  N = 256;
  x = CropInterval(0, 32*pi, N);
  h = 0.002;
  k = [0:N/2-1 0 -N/2+1:-1]' / 16;
  q = 4;
  integrator = @AffineAsymmetric;

  errors = zeros(1, steps);
  for i = 1:steps
    dt = h * i;
    % Both runs save the solution every dt, so their columns are at the same times
    [~, uu] = Solver(dt, x, k, q, 0, integrator, dt);
    [~, uu2] = Solver(dt / 2, x, k, q, 0, integrator, dt);
    n = min(size(uu, 2), size(uu2, 2));
    errors(i) = Error(uu(:, n), uu2(:, n));
  end

  output = [(1:steps) * h; errors];
  dlmwrite('myFile.txt', output, 'delimiter', '\t');

end
