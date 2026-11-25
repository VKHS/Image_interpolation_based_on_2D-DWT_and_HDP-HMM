function z = dh_two_state_assignment(Y, threshold)
%DH_TWO_STATE_ASSIGNMENT Two-state start: 1 = blue (large, Y >= threshold), 2 = red (small).
%   Missing values (NaN) are assigned to red.
z = 2 * ones(size(Y));
z(~isnan(Y) & Y >= threshold) = 1;
end
