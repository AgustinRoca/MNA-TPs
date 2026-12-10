% Weights of the asymmetric affine method of order q. gamas(j) multiplies the
% solution after j Lie-Trotter substeps of size delta_t/j (j = 1..q). They solve
%   sum_j gamas(j) = 1   and   sum_j gamas(j) * j^(-p) = 0   for p = 1..q-1,
% which cancels the error terms in delta_t^(p+1) / j^p.

function gamas = AsymmetricGamas(q)

  j = 1:q;
  matrix = zeros(q);

  for p = 0:q-1
    matrix(p+1, :) = j .^ (-p);
  end

  gamas = matrix \ [1; zeros(q - 1, 1)];

end
