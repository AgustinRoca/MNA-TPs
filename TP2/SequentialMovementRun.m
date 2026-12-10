
N = 256; 
tic 

% method --> 1 - Lie Trotter
% method --> 2 - Strang
% method --> 3 - Ruth
% method --> 4 - Neri
% method --> 5 - Affine Symmetric
% method --> 6 - Affine Asymmetric

method = 6;
IntStart = 0;
IntFin = 32 * pi;
x = CropInterval(IntStart, IntFin,N);
d_t = 0.01;
d_k = (2*pi)/(N*(x(2)-x(1)));
k = [0:N/2-1 0 -N/2+1:-1]' * d_k;

frames = 1;
tensoruu = {};
tensortt = {};
q=10; % order of the affine methods (even for Affine Symmetric)
perturbacion = 1; % 1 to perturb the initial condition in each frame, 0 not to

for i = 1:frames
    if method == 1
        [tt, uu] = Solver(d_t,x,k,q,perturbacion,@LieTrotterIntegrator);
    elseif method == 2
        [tt, uu] = Solver(d_t,x,k,q,perturbacion,@StrangIntegrator);
    elseif method == 3
        [tt, uu] = Solver(d_t,x,k,q,perturbacion,@RuthIntegrator);
    elseif method == 4
        [tt, uu] = Solver(d_t,x,k,q,perturbacion,@NeriIntegrator);
    elseif method == 5
        [tt, uu] = Solver(d_t,x,k,q,perturbacion,@AffineSymmetric);
    elseif method == 6
        [tt, uu] = Solver(d_t,x,k,q,perturbacion,@AffineAsymmetric);
    else
        error('method must be a number from 1 to 6');
    end
    
  tensoruu = [tensoruu uu];
  tensortt = [tensortt tt];
end

h = figure;
filename = 'Movement.gif';
for i = 1:frames
  tt = tensortt{i};
  uu = tensoruu{i};

  surf(tt, x, uu), shading interp, lighting phong, axis tight
  view([-90 90]), colormap(autumn); set(gca, 'zlim', [-5 50])
  light('color', [1 1 0], 'position', [-1, 2, 2])
  material([0.30 0.60 0.60 40.00 1.00])
  drawnow
  frame = getframe(h);
  im = frame2im(frame);
  [imind,cm] = rgb2ind(im,256);
  if i == 1
        imwrite(imind,cm,filename,'gif', 'Loopcount',inf);
    else
        imwrite(imind,cm,filename,'gif','WriteMode','append');
  end
end

toc
