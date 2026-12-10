% Weights of the symmetric affine method of order q (q even). gamas(j) multiplies
% the sum of the two solutions after j substeps of size delta_t/j (j = 1..q/2),
% one starting with the linear part and one with the nonlinear part. Their sum
% only has even powers of 1/j in its error, so the weights solve
%   sum_j gamas(j) = 1/2   and   sum_j gamas(j) * j^(-2p) = 0   for p = 1..q/2-1.

function gamas = SymmetricGamas(q)

  if mod(q, 2) ~= 0
    error('SymmetricGamas: the order q must be even');
  end

  m = q / 2;
  j = 1:m;
  matrix = zeros(m);

  for p = 0:m-1
    matrix(p+1, :) = j .^ (-2 * p);
  end

  gamas = matrix \ [1/2; zeros(m - 1, 1)];

end
