'use client';

import React, { useState } from 'react';
import {
  Search,
  MoreVertical,
  Trash2,
  Download,
  Info,
  MapPin,
  ChevronDown,
  Check,
  Globe
} from 'lucide-react';
import { SpecialistChannel } from '@/types/chat';
import { SpecialistAvatar } from '@/components/common/SpecialistAvatar';
import { BANGALORE_ZONES, BangaloreZone } from '@/data/bangaloreZones';
import { motion, AnimatePresence } from 'framer-motion';

interface ChatHeaderProps {
  channel: SpecialistChannel;
  currentZone?: BangaloreZone;
  onSelectZone?: (zone: BangaloreZone) => void;
  language?: 'en' | 'hi';
  onToggleLanguage?: (lang: 'en' | 'hi') => void;
  onToggleDrawer: () => void;
  onClearChat?: () => void;
  onExportChat?: () => void;
  onSearchInChat?: () => void;
}

export const ChatHeader: React.FC<ChatHeaderProps> = ({
  channel,
  currentZone = BANGALORE_ZONES[0],
  onSelectZone,
  language = 'en',
  onToggleLanguage,
  onToggleDrawer,
  onClearChat,
  onExportChat,
  onSearchInChat
}) => {
  const [showZoneMenu, setShowZoneMenu] = useState(false);

  return (
    <div
      className="h-[59px] min-h-[59px] px-4 flex items-center justify-between border-b select-none z-10 theme-surface"
      style={{
        backgroundColor: 'var(--bg-panel-header)',
        borderColor: 'var(--border-subtle)'
      }}
    >
      {/* Left: Avatar & Contact Info (Clicking toggles Specialist Drawer) */}
      <div
        onClick={onToggleDrawer}
        className="flex items-center gap-3 cursor-pointer py-1 px-1.5 rounded-lg hover:bg-[rgba(134,150,160,0.1)] transition-colors min-w-0"
        title="View Specialist Credentials & Clinical Profile"
      >
        <SpecialistAvatar
          specialist={channel}
          size={40}
          showOnlineDot={true}
          borderMatchColor="var(--bg-panel-header)"
        />

        <div className="flex flex-col min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="text-[16px] font-medium text-[var(--text-primary)] truncate leading-tight">
              {channel.name}
            </h2>
            <span
              className="text-[10px] font-semibold px-1.5 py-0.2 rounded"
              style={{
                backgroundColor: `${channel.avatarColor}1A`,
                color: channel.avatarColor
              }}
            >
              {channel.roleBadge}
            </span>
          </div>

          <p className="text-[13px] leading-tight mt-0.5 truncate">
            {channel.isTyping ? (
              <span className="text-[#00a884] font-medium flex items-center gap-1">
                <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#00a884] animate-ping" />
                typing...
              </span>
            ) : (
              <span className="text-[var(--text-secondary)]">
                {channel.statusSubtitle}
              </span>
            )}
          </p>
        </div>
      </div>

      {/* Right Controls: Bangalore Quick-Zone Selector + Language Toggle + Action Icons */}
      <div className="flex items-center gap-2 text-[var(--icon-default)]">
        {/* Language Toggle Button (Hindi / English) */}
        <motion.button
          whileTap={{ scale: 0.94 }}
          onClick={() => onToggleLanguage?.(language === 'hi' ? 'en' : 'hi')}
          title={
            language === 'hi'
              ? 'Switch consultation language to English'
              : 'परामर्श की भाषा हिन्दी में बदलें (Force Hindi Mode)'
          }
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[12px] font-semibold transition-all shadow-xs"
          style={{
            backgroundColor: language === 'hi' ? 'rgba(0, 168, 132, 0.16)' : 'var(--bg-sidebar)',
            borderColor: language === 'hi' ? '#00a884' : 'var(--border-subtle)',
            color: language === 'hi' ? '#00a884' : 'var(--text-primary)'
          }}
        >
          <Globe size={13} className={language === 'hi' ? 'text-[#00a884]' : 'text-[var(--text-muted)]'} />
          <span className="font-bold">{language === 'hi' ? 'हिन्दी' : 'EN | हिन्दी'}</span>
        </motion.button>

        {/* Bangalore Quick-Zone Location Pill Selector */}
        <div className="relative">
          <motion.button
            whileTap={{ scale: 0.96 }}
            onClick={() => setShowZoneMenu(!showZoneMenu)}
            title="Set Bangalore Location for Nearest Hospital Triage"
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[12px] font-medium transition-colors hover:border-[#00a884] shadow-xs"
            style={{
              backgroundColor: 'var(--bg-sidebar)',
              borderColor: showZoneMenu ? '#00a884' : 'var(--border-subtle)',
              color: 'var(--text-primary)'
            }}
          >
            <MapPin size={13} className="text-[#00a884] shrink-0" />
            <span className="truncate max-w-[130px] hidden sm:inline">
              {currentZone.shortName}
            </span>
            <ChevronDown size={12} className="text-[var(--text-muted)] shrink-0" />
          </motion.button>

          {/* Location Dropdown Menu */}
          <AnimatePresence>
            {showZoneMenu && (
              <motion.div
                initial={{ opacity: 0, y: -4, scale: 0.95 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -4, scale: 0.95 }}
                transition={{ duration: 0.14 }}
                className="absolute right-0 top-10 w-72 rounded-xl shadow-xl border py-2 z-50 select-none overflow-hidden"
                style={{
                  backgroundColor: 'var(--bg-panel-header)',
                  borderColor: 'var(--border-subtle)'
                }}
              >
                <div className="px-3 pb-1.5 mb-1 border-b flex items-center justify-between" style={{ borderColor: 'var(--border-subtle)' }}>
                  <span className="text-[11px] font-bold text-[#00a884] uppercase tracking-wider">
                    Bangalore Triage Location
                  </span>
                  <span className="text-[10px] text-[var(--text-muted)]">
                    GPS Coordinates
                  </span>
                </div>

                <div className="max-h-[300px] overflow-y-auto no-scrollbar space-y-0.5 px-1">
                  {BANGALORE_ZONES.map((zone) => {
                    const isSelected = zone.id === currentZone.id;
                    return (
                      <button
                        key={zone.id}
                        onClick={() => {
                          onSelectZone?.(zone);
                          setShowZoneMenu(false);
                        }}
                        className={`w-full px-2.5 py-1.5 rounded-lg text-left text-[12.5px] flex items-center justify-between transition-colors ${
                          isSelected
                            ? 'bg-[rgba(0,168,132,0.12)] text-[#00a884] font-medium'
                            : 'text-[var(--text-primary)] hover:bg-[rgba(134,150,160,0.12)]'
                        }`}
                      >
                        <div className="flex flex-col min-w-0 pr-2">
                          <span className="truncate">{zone.shortName}</span>
                          <span className="text-[10.5px] text-[var(--text-muted)] truncate">
                            {zone.description}
                          </span>
                        </div>
                        {isSelected && <Check size={14} className="text-[#00a884] shrink-0" />}
                      </button>
                    );
                  })}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <motion.button
          whileTap={{ scale: 0.9 }}
          onClick={onSearchInChat}
          title="Search in Consultation"
          className="w-9 h-9 rounded-full flex items-center justify-center hover:bg-[rgba(134,150,160,0.12)] transition-colors"
        >
          <Search size={18} />
        </motion.button>

        <motion.button
          whileTap={{ scale: 0.9 }}
          onClick={onExportChat}
          title="Export Consultation Transcript"
          className="w-9 h-9 rounded-full flex items-center justify-center hover:bg-[rgba(134,150,160,0.12)] transition-colors"
        >
          <Download size={18} />
        </motion.button>

        <motion.button
          whileTap={{ scale: 0.9 }}
          onClick={onClearChat}
          title="Clear Consultation History"
          className="w-9 h-9 rounded-full flex items-center justify-center hover:bg-[rgba(134,150,160,0.12)] transition-colors"
        >
          <Trash2 size={18} />
        </motion.button>

        <motion.button
          whileTap={{ scale: 0.9 }}
          onClick={onToggleDrawer}
          title="Specialist Info"
          className="w-9 h-9 rounded-full flex items-center justify-center hover:bg-[rgba(134,150,160,0.12)] transition-colors"
        >
          <Info size={19} />
        </motion.button>
      </div>
    </div>
  );
};
