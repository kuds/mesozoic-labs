import type {ClientModule} from '@docusaurus/types';

// Infima gives wide tables their own horizontal scrollbar. Only add a tab
// stop when there is actually something to scroll, including after zoom.
function watchTables() {
  const tables = document.querySelectorAll<HTMLTableElement>('main table');
  if (!tables.length) return;
  const observer = new ResizeObserver(entries => {
    for (const {target} of entries) {
      if (target.scrollWidth > target.clientWidth) target.setAttribute('tabindex', '0');
      else target.removeAttribute('tabindex');
    }
  });
  tables.forEach(table => observer.observe(table));
  return observer;
}

let tableObserver: ResizeObserver | undefined;

// Collapsible sidebar categories without a URL are rendered as links with
// role="button". The browser already handles Enter, but not Space.
function activateCategory(event: KeyboardEvent) {
  if (event.key === ' ' && event.target instanceof HTMLAnchorElement &&
      event.target.matches('.menu__link[role="button"]')) {
    event.preventDefault();
    if (!event.repeat) event.target.click();
  }
}

const accessibility: ClientModule = {
  onRouteDidUpdate({location, previousLocation}) {
    if (!previousLocation) document.addEventListener('keydown', activateCategory);
    tableObserver?.disconnect();
    tableObserver = watchTables();

    if (!previousLocation) return;
    const pageChanged = location.pathname !== previousLocation.pathname;
    const fragmentChanged = location.hash && location.hash !== previousLocation.hash;
    if (!pageChanged && !fragmentChanged) return;

    // Docusaurus scrolls the new route before this callback. Keep the next
    // Tab at that destination, including for same-page section links.
    const anchor = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    const destination = anchor ?? document.querySelector('main');
    if (destination) {
      if (destination.tabIndex < 0) destination.tabIndex = -1;
      destination.focus({preventScroll: true});
    }
  },
};

export default accessibility;
