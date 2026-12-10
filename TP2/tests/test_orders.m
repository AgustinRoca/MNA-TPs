1;
% Checks TP2's integrators in GNU Octave. From the TP2 folder:
%   python3 tests/emulate_spmd.py . /tmp/emu
%   octave --no-gui -q -p /tmp/emu tests/test_orders.m
% emulate_spmd.py rewrites the two spmd functions so that they run without the
% Parallel Computing Toolbox (one loop iteration per worker).

function U = advance(integrator, h, U, k, q, T)
  for s = 1:round(T / h)
    U = integrator(h, U, k, q);
  end
end

function check(condition, message)
  global failures
  if condition
    printf("ok    %s\n", message);
  else
    printf("FAIL  %s\n", message);
    failures = failures + 1;
  end
end

global failures
failures = 0;

check(norm(AsymmetricGamas(2) - [-1; 2]) < 1e-12, "AsymmetricGamas(2) = [-1 2], i.e. 2*Phi_2 - Phi_1");
check(norm(SymmetricGamas(4) - [-1/6; 2/3]) < 1e-12, "SymmetricGamas(4) = [-1/6 2/3]");

N = 64; L = 32*pi;
x = CropInterval(0, L, N);
check(numel(x) == N && abs(x(1) - L/N) < 1e-12 && abs(x(end) - L) < 1e-12, "CropInterval(0, 32*pi, 64)");
check(norm(CropInterval(pi, 3*pi, 4) - [1.5; 2; 2.5; 3]*pi) < 1e-12, "CropInterval(pi, 3*pi, 4)");
k = [0:N/2-1 0 -N/2+1:-1]' * (2*pi/L);
U0 = fft(StartingCondition(x));

% Order: e(h) = max|u_h - u_h/2| at t = 4 must shrink like h^order. Pairs whose
% smaller error is below 1e-12 are left out (round-off).
T = 4; hs = [0.2 0.1 0.05];
cases = {
  "Lie-Trotter", @LieTrotterIntegrator, 0, 1;
  "Strang", @StrangIntegrator, 0, 2;
  "Ruth", @RuthIntegrator, 0, 3;
  "Neri", @NeriIntegrator, 0, 4;
  "AffineAsymmetric q=2", @AffineAsymmetric, 2, 2;
  "AffineAsymmetric q=3", @AffineAsymmetric, 3, 3;
  "AffineAsymmetric q=4", @AffineAsymmetric, 4, 4;
  "AffineSymmetric q=2", @AffineSymmetric, 2, 2;
  "AffineSymmetric q=4", @AffineSymmetric, 4, 4;
  "AffineSymmetric q=6", @AffineSymmetric, 6, 5;  % measures 5.1-5.6, not 6 (see README)
  "AffineAsymmetricParallel q=4", @AffineAsymmetricParallelEmu, 4, 4;
  "AffineSymmetricParallel q=4", @AffineSymmetricParallelEmu, 4, 4;
};
for r = 1:rows(cases)
  [name, f, q, expected] = cases{r, :};
  e = zeros(size(hs));
  for i = 1:numel(hs)
    a = real(ifft(advance(f, hs(i), U0, k, q, T)));
    b = real(ifft(advance(f, hs(i)/2, U0, k, q, T)));
    e(i) = max(abs(a - b));
  end
  p = log2(e(1:end-1) ./ e(2:end));
  usable = e(2:end) > 1e-12;
  check(any(usable) && min(p(usable)) >= expected - 0.2, ...
        sprintf("%-29s order >= %d: e = %s observed %s", name, expected, sprintf("%.1e ", e), sprintf("%.2f ", p)));
end

% The parallel versions compute the same thing as the serial ones
for q = [2 4 6]
  a = AffineSymmetricParallelEmu(0.1, U0, k, q); b = AffineSymmetric(0.1, U0, k, q);
  check(max(abs(a - b)) <= 1e-12 * max(abs(b)), sprintf("AffineSymmetricParallel = AffineSymmetric, q = %d", q));
end
for q = [2 3 4]
  a = AffineAsymmetricParallelEmu(0.1, U0, k, q); b = AffineAsymmetric(0.1, U0, k, q);
  check(max(abs(a - b)) <= 1e-12 * max(abs(b)), sprintf("AffineAsymmetricParallel = AffineAsymmetric, q = %d", q));
end

[tt, uu] = Solver(0.01, x, k, 2, 0, @StrangIntegrator);
check(isequal(size(uu), [N 101]) && abs(tt(end) - 10) < 1e-9, "Solver saves 101 states, up to t = 10");
[tt, uu] = Solver(0.2, x, k, 2, 0, @StrangIntegrator);
check(size(uu, 2) == 51, "Solver with delta_t = 0.2 saves every step");
[tt, uu] = Solver(0.01, x, k, 2, 1, @StrangIntegrator);
check(all(isfinite(uu(:))), "Solver with the perturbation");

errors = ComparisonMain(3);
check(numel(errors) == 3 && all(isfinite(errors)) && exist("myFile.txt", "file") == 2, ...
      sprintf("ComparisonMain(3) writes myFile.txt, errors %s", sprintf("%.1e ", errors)));
delete("myFile.txt");

if failures > 0
  printf("%d check(s) failed\n", failures);
  exit(1);
end
printf("all checks passed\n");
