import React, {useEffect, useRef} from 'react';
import {useNavbarMobileSidebar, useNavbarSecondaryMenu} from '@docusaurus/theme-common/internal';
import SidebarLayout from '@theme-original/Navbar/MobileSidebar/Layout';
import type {Props} from '@theme/Navbar/MobileSidebar/Layout';

// Let the browser keep the covered page inert and restore focus to the toggle.
// Docusaurus still owns the menus, history handling and body scroll lock.
export default function MobileSidebarLayout(props: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const {shown, toggle} = useNavbarMobileSidebar();
  const {shown: secondary} = useNavbarSecondaryMenu();

  useEffect(() => {
    const menu = dialog.current!;
    if (!shown) {
      menu.close();
      return;
    }
    if (!menu.open) menu.showModal();
    // Move focus again when "Back to main menu" hides the current panel.
    const firstLink = menu.querySelector<HTMLElement>('.navbar-sidebar__item:not([inert]) a');
    const close = menu.querySelector<HTMLButtonElement>('.navbar-sidebar__close');
    (secondary ? close : firstLink ?? close)?.focus();
  }, [secondary, shown]);

  return (
    <dialog ref={dialog} className="mobile-navigation" aria-label="Navigation"
      onCancel={event => { event.preventDefault(); toggle(); }}
      onClick={event => { if (event.target === dialog.current) toggle(); }}>
      <SidebarLayout {...props} />
    </dialog>
  );
}
