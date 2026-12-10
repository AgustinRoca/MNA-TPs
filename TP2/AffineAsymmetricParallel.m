function U = AffineAsymmetricParallel(delta_t, U, k, q)
% Worker j integrates with j Lie-Trotter substeps of size delta_t/j and applies its weight.

X = U;

gamas = AsymmetricGamas(q);

spmd(q)

    j = labindex;
    for it = 1:j
        X = NoLineal(delta_t/j, Lineal(delta_t/j, X, k), k);
    end
    X = gamas(j) .* X;

end

for i = 2:q
    X{1} = X{1} +X{i};
end

U = X{1};

end
