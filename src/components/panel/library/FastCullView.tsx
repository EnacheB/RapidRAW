import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { List, RowComponentProps, useListCallbackRef } from 'react-window';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Star as StarIcon } from 'lucide-react';
import { toast } from 'react-toastify';
import { Invokes } from '../../../types/invokes';
import { ImageFile } from '../../../types/library';
import { LibraryDisplayMode, ThumbnailAspectRatio } from '../../../types/settings';
import { useEditorStore } from '../../../store/useEditorStore';
import { useLibraryStore } from '../../../store/useLibraryStore';
import { useProcessStore } from '../../../store/useProcessStore';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { useUIStore } from '../../../store/useUIStore';
import { useCullFullScreen, useLibraryActions } from '../../../hooks/useLibraryActions';
import { getDevicePixelRatio } from '../../../utils/displayScale';
import FlagToggles from './FlagToggles';
import { Thumbnail } from './LibraryItems';

// Photos kept decoded on each side of the shown one; each 24 MP photo takes ~130 MB.
const PREFETCH_BEHIND = 1;
const PREFETCH_AHEAD = 1;

const STRIP_WIDTH = 132;
const NOOP = () => {};

interface Shown {
  path: string;
  width: number;
  height: number;
}

// The photo fitted to the stage, or at 100% with `center` (0–1 across the photo) in the
// middle of the stage.
interface View {
  zoomed: boolean;
  center: [number, number];
}

const FIT: View = { zoomed: false, center: [0.5, 0.5] };

const cssColor = (name: string): [number, number, number, number] => {
  const rgb = getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .match(/[\d.]+/g)
    ?.map(Number);
  return rgb && rgb.length >= 3 ? [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, 1] : [0, 0, 0, 1];
};

// The photo's rectangle in CSS pixels, relative to the stage.
function photoRect(stage: DOMRect, shown: Shown, view: View) {
  const dpr = getDevicePixelRatio();
  const fit = Math.min(stage.width / shown.width, stage.height / shown.height, 1 / dpr);
  const scale = view.zoomed ? 1 / dpr : fit;
  const width = shown.width * scale;
  const height = shown.height * scale;
  // A photo smaller than the stage is centred; a larger one covers it.
  const place = (size: number, room: number, center: number) =>
    size <= room ? (room - size) / 2 : Math.min(0, Math.max(room - size, room / 2 - center * size));
  return {
    x: place(width, stage.width, view.center[0]),
    y: place(height, stage.height, view.center[1]),
    width,
    height,
  };
}

interface StripProps {
  imageList: ImageFile[];
  imageRatings: Record<string, number>;
  activePath: string | null;
  thumbnailAspectRatio: ThumbnailAspectRatio;
  onImageClick: (path: string) => void;
  onRequestThumbnails?: (paths: string[]) => void;
}

function StripRow({
  index,
  style,
  imageList,
  imageRatings,
  activePath,
  thumbnailAspectRatio,
  onImageClick,
  onRequestThumbnails,
}: RowComponentProps<StripProps>) {
  const image = imageList[index];
  useEffect(() => onRequestThumbnails?.([image.path]), [image.path, onRequestThumbnails]);
  return (
    <div style={style} className="px-2 py-1">
      <Thumbnail
        path={image.path}
        isActive={image.path === activePath}
        isSelected={false}
        rating={imageRatings?.[image.path] || 0}
        flag={image.flag}
        tags={image.tags}
        isEdited={image.is_edited}
        aspectRatio={
          thumbnailAspectRatio === ThumbnailAspectRatio.Justified ? ThumbnailAspectRatio.Contain : thumbnailAspectRatio
        }
        showFileInfo={false}
        onImageClick={onImageClick}
        // A click moves the strip under the pointer, so a second one would land on another photo.
        onImageDoubleClick={NOOP}
        onContextMenu={NOOP}
        onLoad={NOOP}
      />
    </div>
  );
}

// The folder's photos in one column, the shown one kept in the middle.
function Strip(props: StripProps) {
  const [list, setList] = useListCallbackRef();
  const [height, setHeight] = useState(0);
  const index = props.imageList.findIndex((img) => img.path === props.activePath);
  useEffect(() => {
    if (list && index >= 0 && height > 0) list.scrollToRow({ index, align: 'center', behavior: 'instant' });
  }, [list, index, height]);
  return (
    <div style={{ width: STRIP_WIDTH }} className="shrink-0 bg-bg-secondary border-l border-surface">
      <List
        listRef={setList}
        rowCount={props.imageList.length}
        rowHeight={STRIP_WIDTH - 8}
        rowComponent={StripRow}
        rowProps={props}
        onResize={(size) => setHeight(size.height)}
        className="[scrollbar-width:none]"
      />
    </div>
  );
}

// Each photo's camera JPEG at full size on the direct display, with the neighbours loaded
// ahead so a step only switches pictures. Upstream's compare view (CullingView) develops
// each RAW instead.
interface FastCullViewProps {
  imageList: ImageFile[];
  imageRatings: Record<string, number>;
  activePath: string | null;
  onRequestThumbnails?: (paths: string[]) => void;
  thumbnailAspectRatio: ThumbnailAspectRatio;
  setDisplayMode: (mode: LibraryDisplayMode) => void;
}

export default function FastCullView({
  imageList,
  imageRatings,
  activePath,
  onRequestThumbnails,
  thumbnailAspectRatio,
  setDisplayMode,
}: FastCullViewProps) {
  const { t } = useTranslation();
  const setLibrary = useLibraryStore((s) => s.setLibrary);
  const exif = useLibraryStore((s) => (activePath ? s.exifByPath[activePath] : undefined)) || {};
  const useDirectDisplay = useSettingsStore((s) => s.appSettings?.useWgpuRenderer) !== false;
  const thumbnail = useProcessStore((s) => (activePath ? s.thumbnails[activePath] : undefined));
  const { handleRate, handleToggleFlag } = useLibraryActions();
  // The library stays mounted, hidden, behind the editor, which then owns the display.
  const isVisible = useUIStore((s) => s.activeView === 'library');
  const isFullScreen = useCullFullScreen();

  const stageRef = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState<Shown | null>(null);
  const [hasDisplay, setHasDisplay] = useState(useDirectDisplay);
  const [view, setView] = useState<View>(FIT);
  const drag = useRef<{ x: number; y: number; center: [number, number]; moved: boolean } | null>(null);

  const select = useCallback(
    (path: string) => setLibrary({ libraryActivePath: path, multiSelectedPaths: [path], selectionAnchorPath: path }),
    [setLibrary],
  );

  useEffect(() => {
    if (imageList.length > 0 && !imageList.some((img: ImageFile) => img.path === activePath)) {
      select(imageList[0].path);
    }
  }, [imageList, activePath, select]);

  // `cull_show` swaps the display's photo and the transform update below draws it. One
  // request at a time, so the photo on the display is always the one `shown` names.
  const imageListRef = useRef<ImageFile[]>(imageList);
  imageListRef.current = imageList;
  const inFlight = useRef(false);
  const wanted = useRef<string | null>(null);
  const showWanted = useCallback(() => {
    const path = wanted.current;
    if (inFlight.current || !path) return;
    const list = imageListRef.current;
    const index = list.findIndex((img) => img.path === path);
    const neighbours = [
      ...list.slice(index + 1, index + 1 + PREFETCH_AHEAD),
      ...list.slice(Math.max(0, index - PREFETCH_BEHIND), index).reverse(),
    ].map((img) => img.path);
    inFlight.current = true;
    invoke<[number, number] | null>(Invokes.CullShow, { path, neighbours })
      .then((size) => {
        if (!size) {
          setHasDisplay(false);
        } else if (wanted.current === path) {
          // The display now holds this view's picture: the editor renders its own photo
          // again and takes the display back when it is next shown.
          useEditorStore.getState().setEditor({ wgpuPhase: 'hidden' });
          setView(FIT);
          setShown({ path, width: size[0], height: size[1] });
        }
      })
      .catch((err) => {
        // Errors for a photo no longer wanted are the view closing or moving on meanwhile.
        if (wanted.current !== path) return;
        // The thumbnail stands in, so the photo you rate is never another one.
        setShown(null);
        console.error('Cull view could not show', path, err);
        toast.error(`Could not show ${path}: ${err}`);
      })
      .finally(() => {
        inFlight.current = false;
        if (wanted.current !== path) showWanted();
      });
  }, []);

  useEffect(() => {
    if (!hasDisplay || !activePath || !isVisible) return;
    wanted.current = activePath;
    showWanted();
  }, [activePath, hasDisplay, isVisible, showWanted]);

  // Frees the decoded photos whenever the view is closed or hidden.
  useEffect(() => {
    if (!isVisible) return;
    return () => {
      wanted.current = null;
      setShown(null);
      invoke(Invokes.CullClose);
    };
  }, [isVisible]);

  // The previous photo stays up until the next one is ready, ~0.1 s when it was prefetched.
  const isShown = hasDisplay && shown !== null;

  // Places the direct display's photo under the stage, which is transparent while it shows.
  useLayoutEffect(() => {
    const stage = stageRef.current;
    if (!stage || !shown || !isShown) return;
    const sync = () => {
      const box = stage.getBoundingClientRect();
      const rect = photoRect(box, shown, view);
      const dpr = getDevicePixelRatio();
      invoke(Invokes.UpdateWgpuTransform, {
        payload: {
          windowWidth: window.innerWidth * dpr,
          windowHeight: window.innerHeight * dpr,
          x: (box.left + rect.x) * dpr,
          y: (box.top + rect.y) * dpr,
          width: rect.width * dpr,
          height: rect.height * dpr,
          clipX: box.left * dpr,
          clipY: box.top * dpr,
          clipWidth: box.width * dpr,
          clipHeight: box.height * dpr,
          bgPrimary: cssColor('--app-bg-primary'),
          bgSecondary: cssColor('--app-bg-secondary'),
          pixelated: view.zoomed,
          // No before/after split: the whole stage shows the photo.
          splitOrigin: [0, 0],
          splitNormal: [0, 0],
          splitOffset: [0, 0],
          // The name `cull_show` gives the picture.
          path: `cull:${shown.path}`,
        },
      }).catch((err) => console.error('Cull view could not place the photo', err));
    };
    sync();
    const observer = new ResizeObserver(sync);
    observer.observe(stage);
    return () => observer.disconnect();
  }, [shown, isShown, view]);

  const toggleZoom = useCallback(
    (at?: [number, number]) => setView((v) => (v.zoomed ? FIT : { zoomed: true, center: at ?? [0.5, 0.5] })),
    [],
  );

  useEffect(() => {
    if (!isVisible) return;
    const onKey = (e: KeyboardEvent) => {
      if (document.activeElement?.tagName === 'INPUT' || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.code === 'KeyZ' || e.code === 'Space') {
        e.preventDefault();
        toggleZoom();
      }
    };
    window.addEventListener('keydown', onKey);
    useUIStore.getState().setCustomEscapeHandler(() => {
      const ui = useUIStore.getState();
      if (ui.isFullScreen) ui.toggleFullScreen();
      else setDisplayMode(LibraryDisplayMode.Grid);
    });
    return () => {
      window.removeEventListener('keydown', onKey);
      useUIStore.getState().setCustomEscapeHandler(null);
    };
  }, [toggleZoom, setDisplayMode, isVisible]);

  const onPointerDown = (e: React.PointerEvent) => {
    drag.current = { x: e.clientX, y: e.clientY, center: view.center, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d || !shown || !view.zoomed) return;
    const dpr = getDevicePixelRatio();
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
    setView({
      zoomed: true,
      center: [d.center[0] - (dx * dpr) / shown.width, d.center[1] - (dy * dpr) / shown.height],
    });
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved || !shown || !stageRef.current) return;
    const box = stageRef.current.getBoundingClientRect();
    const rect = photoRect(box, shown, view);
    toggleZoom([(e.clientX - box.left - rect.x) / rect.width, (e.clientY - box.top - rect.y) / rect.height]);
  };

  const index = imageList.findIndex((img: ImageFile) => img.path === activePath);
  const image: ImageFile | undefined = imageList[index];
  if (!image) {
    return <div className="m-auto text-text-secondary">{t('library.fastCull.empty')}</div>;
  }

  const rating = imageRatings?.[image.path] || 0;
  const shot = [
    `${index + 1} / ${imageList.length}`,
    image.path.split('?')[0].split(/[\\/]/).pop(),
    exif.DateTimeOriginal,
    exif.ExposureTime,
    exif.FNumber,
    exif.PhotographicSensitivity && `ISO ${exif.PhotographicSensitivity}`,
  ].filter(Boolean);

  return (
    <div className="flex flex-col w-full h-full min-h-0">
      <div className="flex flex-1 min-h-0">
        <div
          ref={stageRef}
          className={clsx(
            'flex-1 min-w-0 relative overflow-hidden select-none',
            !isShown && 'bg-bg-secondary',
            view.zoomed ? 'cursor-zoom-out' : 'cursor-zoom-in',
          )}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
        >
          {!isShown && thumbnail && (
            // Stands in until the first photo is on the display.
            <img alt="" src={thumbnail} className="absolute inset-0 w-full h-full object-contain p-4" />
          )}
          <div className="absolute right-3 top-3 px-2.5 py-1 rounded-md bg-black/60 text-xs text-white/80 pointer-events-none">
            {shot.join(' · ')}
          </div>
          {view.zoomed && (
            <div className="absolute right-3 bottom-3 px-2.5 py-1 rounded-md bg-black/60 text-xs text-white/80 pointer-events-none">
              100%
            </div>
          )}
          <div
            className="absolute left-1/2 bottom-3 -translate-x-1/2 flex items-center gap-1.5 px-3 py-2 rounded-xl bg-black/70"
            onPointerDown={(e) => e.stopPropagation()}
            onPointerUp={(e) => e.stopPropagation()}
          >
            {[1, 2, 3, 4, 5].map((star) => (
              <button
                key={star}
                onClick={() => handleRate(star, [image.path])}
                className="transition-transform active:scale-95 hover:scale-110"
              >
                <StarIcon
                  size={18}
                  className={star <= rating ? 'fill-accent text-accent' : 'text-white/30 hover:text-white/80'}
                />
              </button>
            ))}
            <div className="w-px h-4 bg-white/20 mx-1" />
            <FlagToggles
              flag={image.flag ?? null}
              onToggle={(flag) => handleToggleFlag(flag, [image.path])}
              inactiveClassName="text-white/30 hover:text-white/80"
            />
          </div>
        </div>
        <Strip
          imageList={imageList}
          imageRatings={imageRatings}
          activePath={activePath}
          thumbnailAspectRatio={thumbnailAspectRatio}
          onImageClick={select}
          onRequestThumbnails={onRequestThumbnails}
        />
      </div>
      {!isFullScreen && (
        <div className="flex justify-center py-1.5 text-xs text-text-secondary bg-bg-secondary rounded-b-lg">
          {t('library.fastCull.hints')}
        </div>
      )}
    </div>
  );
}
