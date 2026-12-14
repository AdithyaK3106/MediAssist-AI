'use client';

import React from 'react';
import {
  MessageSquare,
  Stethoscope,
  Star,
  Sun,
  Moon,
  Settings,
  User,
  ShieldAlert
} from 'lucide-react';
import { useTheme } from '@/context/ThemeContext';
import { motion } from 'framer-motion';

interface NavRailProps {
  totalUnreadCount: number;
  activeNavTab: string;
  setActiveNavTab: (tab: string) => void;
  onOpenDirectory?: () => void;
  onOpenStarred?: () => void;
  language?: 'en' | 'hi';
  onToggleLanguage?: (lang: 'en' | 'hi') => void;
}

export const NavRail: React.FC<NavRailProps> = ({
  totalUnreadCount,
  activeNavTab,
  setActiveNavTab,
  onOpenDirectory,
  onOpenStarred,
  language = 'en',
  onToggleLanguage
}) => {
  const { theme, toggleTheme } = useTheme();

  return (
    <aside
      className="w-[60px] min-w-[60px] h-full flex flex-col items-center py-3 border-r theme-surface z-30 select-none justify-between"
      style={{
        backgroundColor: 'var(--bg-nav-rail)',
        borderColor: 'var(--border-subtle)'
      }}
    >
      {/* Top Navigation Stack */}
      <div className="flex flex-col items-center gap-2 w-full">
        {/* Chats Tab */}
        <button
          onClick={() => setActiveNavTab('chats')}
          title="Chats"
          className="relative w-10 h-10 rounded-full flex items-center justify-center transition-colors duration-150"
          style={{
            backgroundColor:
              activeNavTab === 'chats' ? 'rgba(134, 150, 160, 0.18)' : 'transparent',
            color: activeNavTab === 'chats' ? 'var(--brand-emerald)' : 'var(--icon-default)'
          }}
        >
          <MessageSquare size={20} />
          {totalUnreadCount > 0 && (
            <span className="absolute -top-1 -right-1 min-w-[18px] h-[18px] rounded-full bg-[#00a884] text-white text-[10px] font-bold flex items-center justify-center px-1 shadow-sm">
              {totalUnreadCount > 99 ? '99+' : totalUnreadCount}
            </span>
          )}
        </button>

        {/* Specialist Directory */}
        <button
          onClick={() => {
            setActiveNavTab('directory');
            onOpenDirectory?.();
          }}
          title="Specialist Directory"
          className="w-10 h-10 rounded-full flex items-center justify-center transition-colors duration-150 hover:bg-[rgba(134,150,160,0.12)]"
          style={{
            backgroundColor:
              activeNavTab === 'directory' ? 'rgba(134, 150, 160, 0.18)' : 'transparent',
            color: activeNavTab === 'directory' ? 'var(--brand-emerald)' : 'var(--icon-default)'
          }}
        >
          <Stethoscope size={20} />
        </button>

        {/* Starred / Medical Archive */}
        <button
          onClick={() => {
            setActiveNavTab('starred');
            onOpenStarred?.();
          }}
          title="Saved Clinical Summaries"
          className="w-10 h-10 rounded-full flex items-center justify-center transition-colors duration-150 hover:bg-[rgba(134,150,160,0.12)]"
          style={{
            backgroundColor:
              activeNavTab === 'starred' ? 'rgba(134, 150, 160, 0.18)' : 'transparent',
            color: activeNavTab === 'starred' ? 'var(--brand-emerald)' : 'var(--icon-default)'
          }}
        >
          <Star size={20} />
        </button>
      </div>

      {/* Bottom Stack: Language, Theme, Settings, Profile */}
      <div className="flex flex-col items-center gap-2.5 w-full mt-auto">
        {/* Language Toggle Button */}
        <motion.button
          onClick={() => onToggleLanguage?.(language === 'hi' ? 'en' : 'hi')}
          title={language === 'hi' ? 'Switch to English' : 'हिन्दी में बदलें (Force Hindi Mode)'}
          whileTap={{ scale: 0.88 }}
          className="w-10 h-10 rounded-full flex items-center justify-center transition-colors duration-150 text-[12px] font-bold hover:bg-[rgba(134,150,160,0.12)]"
          style={{
            backgroundColor:
              language === 'hi' ? 'rgba(0, 168, 132, 0.22)' : 'transparent',
            color: language === 'hi' ? 'var(--brand-emerald)' : 'var(--icon-default)'
          }}
        >
          {language === 'hi' ? 'हि' : 'EN'}
        </motion.button>

        {/* Theme Toggle Button */}
        <motion.button
          onClick={toggleTheme}
          title={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Mode`}
          whileTap={{ scale: 0.88 }}
          className="w-10 h-10 rounded-full flex items-center justify-center transition-colors duration-150 hover:bg-[rgba(134,150,160,0.12)] text-[var(--icon-default)]"
        >
          <motion.div
            initial={false}
            animate={{ rotate: theme === 'dark' ? 180 : 0 }}
            transition={{ duration: 0.25 }}
          >
            {theme === 'dark' ? (
              <Sun size={20} className="text-amber-400" />
            ) : (
              <Moon size={20} />
            )}
          </motion.div>
        </motion.button>

        {/* Settings */}
        <button
          onClick={() => setActiveNavTab('settings')}
          title="Settings & Medical Disclaimer"
          className="w-10 h-10 rounded-full flex items-center justify-center transition-colors duration-150 hover:bg-[rgba(134,150,160,0.12)] text-[var(--icon-default)]"
          style={{
            backgroundColor:
              activeNavTab === 'settings' ? 'rgba(134, 150, 160, 0.18)' : 'transparent',
            color: activeNavTab === 'settings' ? 'var(--brand-emerald)' : 'var(--icon-default)'
          }}
        >
          <Settings size={20} />
        </button>

        {/* Patient Profile Avatar */}
        <div
          title="Patient Profile: Alex (Male, 28)"
          className="w-8 h-8 rounded-full bg-[#00a884] text-white text-xs font-semibold flex items-center justify-center cursor-pointer shadow-sm hover:opacity-90"
        >
          PT
        </div>
      </div>
    </aside>
  );
};
