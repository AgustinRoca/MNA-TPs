function U = AffineSymmetricParallel(delta_t, U, k, q)
  % Worker j (j <= q/2) integrates with j substeps starting with the linear part;
  % worker q/2 + j does the same starting with the nonlinear part. q must be even.

  X = U;

  m = q / 2;

  gamas = SymmetricGamas(q);

  spmd(q)

    if labindex <= m
      j = labindex;
      for i = 1:j
        X = NoLineal(delta_t/j, Lineal(delta_t/j, X, k), k); %I-
      end
    else
      j = labindex - m;
      for i = 1:j
        X = Lineal(delta_t/j, NoLineal(delta_t/j, X, k), k); %I+
      end
    end

    X = gamas(j) .* X;

  end

  for i = 2:q
      X{1} = X{1} +X{i};
  end

  U = X{1};
  
end
