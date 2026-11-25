function ch = dh_children(B0)
%DH_CHILDREN (2n x 2m) level-0 band -> (n*m x 4) children (0,0),(0,1),(1,0),(1,1), row-major parents.
rm = @(A) reshape(A.', [], 1);
ch = [rm(B0(1:2:end, 1:2:end)), rm(B0(1:2:end, 2:2:end)), ...
      rm(B0(2:2:end, 1:2:end)), rm(B0(2:2:end, 2:2:end))];
end
