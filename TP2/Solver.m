  % delta_t: time step
  % x: values of x
  % k: values of k
  % q: order of the integrator
  % p: 1 to perturb the initial condition, 0 not to. The perturbation multiplies
  %    x by one random factor between 0.995 and 1.005, the same for the whole grid
  % integrator: function handle, U = integrator(delta_t, U, k, q)
  % save_every: time between saved states (optional, tmax/100 by default)
  % tt, uu: the saved times and the solution at each of them (one column each)

function [tt, uu] = Solver(delta_t,x,k,q,p,integrator,save_every)
  
  tmax = 10;
  if nargin < 7
    save_every = tmax / 100;
  end
  nmax = round(tmax / delta_t);
  nplt = max(1, round(save_every / delta_t));
  perturbance = x * (rand * 0.01 - 0.005) * p; 
  px = x + perturbance;

  
  u = StartingCondition(px);

  U = fft(u);


  saves = floor(nmax / nplt) + 1;
  uu = zeros(numel(u), saves);
  tt = zeros(1, saves);
  uu(:, 1) = u;
  saved = 1;
  for n = 1:nmax
      t = n * delta_t;

      U = integrator(delta_t, U, k, q);

      if mod(n, nplt) == 0
        saved = saved + 1;
        uu(:, saved) = real(ifft(U));
        tt(saved) = t;
      end
  end
end
