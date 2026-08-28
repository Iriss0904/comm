function save_figure_highres(fig, filepath)
%SAVE_FIGURE_HIGHRES Save figure as PNG at increased resolution (300 DPI).

if nargin < 2
    error('save_figure_highres: usage save_figure_highres(fig, filepath)');
end
filepath = char(filepath);

[~, ~, ext] = fileparts(filepath);
if isempty(ext)
    filepath = [filepath, '.png'];
end

if exist('exportgraphics', 'file') == 2
    exportgraphics(fig, filepath, 'Resolution', 300, 'BackgroundColor', 'white');
else
    print(fig, filepath, '-dpng', '-r300');
end

end
