function PC = dh_phase_congruency(im)
%DH_PHASE_CONGRUENCY Phase congruency (Kovesi) with the parameters used by FSIM.
%   4 scales, 4 orientations, minimum wavelength 6, multiplier 2,
%   sigmaOnf 0.55, dThetaOnSigma 1.2, noise compensation k = 2.
nscale = 4; norient = 4; minWaveLength = 6; mult = 2;
sigmaOnf = 0.55; dThetaOnSigma = 1.2; k = 2.0; epsilon = 1e-4;
im = double(im);
[rows, cols] = size(im);
imfft = fft2(im);
[x, y] = grid_xy(rows, cols);
radius = ifftshift(sqrt(x .^ 2 + y .^ 2));
theta = ifftshift(atan2(-y, x));
radius(1, 1) = 1;
sint = sin(theta);
cost = cos(theta);
lp = ifftshift(1 ./ (1 + (sqrt(x .^ 2 + y .^ 2) / 0.45) .^ (2 * 15)));
thetaSigma = pi / norient / dThetaOnSigma;
logGabor = cell(1, nscale);
for s = 1:nscale
    wavelength = minWaveLength * mult ^ (s - 1);
    fo = 1 / wavelength;
    lg = exp(-(log(radius / fo)) .^ 2 / (2 * log(sigmaOnf) ^ 2)) .* lp;
    lg(1, 1) = 0;
    logGabor{s} = lg;
end
EnergyAll = zeros(rows, cols);
AnAll = zeros(rows, cols);
for o = 1:norient
    angl = (o - 1) * pi / norient;
    ds = sint * cos(angl) - cost * sin(angl);
    dc = cost * cos(angl) + sint * sin(angl);
    dtheta = abs(atan2(ds, dc));
    spread = exp(-dtheta .^ 2 / (2 * thetaSigma ^ 2));
    sumE = zeros(rows, cols); sumO = zeros(rows, cols); sumAn = zeros(rows, cols);
    EO = cell(1, nscale);
    ifftFilt = cell(1, nscale);
    EM_n = 0;
    for s = 1:nscale
        filt = logGabor{s} .* spread;
        ifftFilt{s} = real(ifft2(filt)) * sqrt(rows * cols);
        EO{s} = ifft2(imfft .* filt);
        sumAn = sumAn + abs(EO{s});
        sumE = sumE + real(EO{s});
        sumO = sumO + imag(EO{s});
        if s == 1
            EM_n = sum(filt(:) .^ 2);
        end
    end
    XEnergy = sqrt(sumE .^ 2 + sumO .^ 2) + epsilon;
    MeanE = sumE ./ XEnergy;
    MeanO = sumO ./ XEnergy;
    Energy = zeros(rows, cols);
    for s = 1:nscale
        E = real(EO{s});
        O = imag(EO{s});
        Energy = Energy + E .* MeanE + O .* MeanO - abs(E .* MeanO - O .* MeanE);
    end
    medianE2n = median(abs(EO{1}(:)) .^ 2);
    meanE2n = -medianE2n / log(0.5);
    noisePower = meanE2n / EM_n;
    EstSumAn2 = zeros(rows, cols);
    for s = 1:nscale
        EstSumAn2 = EstSumAn2 + ifftFilt{s} .^ 2;
    end
    EstSumAiAj = zeros(rows, cols);
    for si = 1:nscale-1
        for sj = si+1:nscale
            EstSumAiAj = EstSumAiAj + ifftFilt{si} .* ifftFilt{sj};
        end
    end
    EstNoiseEnergy2 = 2 * noisePower * sum(EstSumAn2(:)) + 4 * noisePower * sum(EstSumAiAj(:));
    tau = sqrt(EstNoiseEnergy2 / 2);
    EstNoiseEnergy = tau * sqrt(pi / 2);
    EstNoiseEnergySigma = sqrt((2 - pi / 2) * tau ^ 2);
    T = (EstNoiseEnergy + k * EstNoiseEnergySigma) / 1.7;
    Energy = max(Energy - T, 0);
    EnergyAll = EnergyAll + Energy;
    AnAll = AnAll + sumAn;
end
PC = EnergyAll ./ AnAll;
end

function [x, y] = grid_xy(rows, cols)
if mod(cols, 2)
    xr = (-(cols - 1) / 2:(cols - 1) / 2) / (cols - 1);
else
    xr = (-cols / 2:(cols / 2 - 1)) / cols;
end
if mod(rows, 2)
    yr = (-(rows - 1) / 2:(rows - 1) / 2) / (rows - 1);
else
    yr = (-rows / 2:(rows / 2 - 1)) / rows;
end
[x, y] = meshgrid(xr, yr);
end
