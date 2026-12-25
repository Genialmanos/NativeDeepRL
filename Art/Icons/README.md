# Icon sources

These six SVG files are the sources of the icon textures in
`Content/Demo_Plugin/img/`. They were drawn
for this project on 4 December 2026 from plain geometry. They replace icons of unknown origin,
and they are covered by the project's licence ([LICENSE.txt](../../LICENSE.txt), MIT).

Unreal does not use this folder: the textures carry the pixels.

| Source | Texture | Size (px) | Used by |
| --- | --- | --- | --- |
| `Cross_img.svg` | `img/Cross_img` | 2000 × 2000 | `Widget_menu`, `WBP_Error_window`, `WBP_NetworkLayerRow`, `WBP_preset_save` |
| `folder_icon.svg` | `img/folder_icon` | 512 × 512 | `Widget_menu` |
| `play.svg` | `img/play` | 610 × 673 | `Widget_menu` |
| `refresh_icon.svg` | `img/refresh_icon` | 512 × 512 | `Widget_menu` |
| `refresh_white_icon.svg` | `img/refresh_white_icon` | 512 × 512 | `Widget_menu` |
| `save_icon.svg` | `img/save_icon` | 512 × 512 | `Widget_menu`, `WBP_preset_save` |

## Changing an icon

1. Edit the SVG. Keep its `width` and `height`, so that the widgets keep their layout.
2. Export it to the PNG of the same name, at the same size and with a transparent background, with
   any SVG editor.
3. In the editor, reimport the texture from its PNG (**Reimport** in the Content Browser) and
   save only that texture. A reimport keeps the texture's settings: compression, mipmaps,
   texture group and streaming.
