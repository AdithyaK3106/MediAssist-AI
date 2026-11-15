'use client';

import React, { useState, useMemo } from 'react';
import {
  Search,
  ArrowLeft,
  X,
  MessageSquarePlus,
  MoreVertical,
  Filter
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  ChannelId,
  FilterCategory,
  SpecialistChannel,
  SpecialistStateStore
} from '@/types/chat';
import { SpecialistRow } from './SpecialistRow';

interface ChannelSidebarProps {
  channels: SpecialistStateStore;
  activeChannelId: ChannelId;
  onSelectChannel: (id: ChannelId) => void;
  onNewConsultation?: () => void;
  onOpenMenu?: () => void;
}

export const ChannelSidebar: React.FC<ChannelSidebarProps> = ({
  channels,
  activeChannelId,
  onSelectChannel,
  onNewConsultation,
  onOpenMenu
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [isSearchFocused, setIsSearchFocused] = useState(false);
  const [activeFilter, setActiveFilter] = useState<FilterCategory>('all');

  // Filter and sort the channels
  const { pinnedChannels, unpinnedChannels } = useMemo(() => {
    const list = Object.values(channels);

    // Filter by search query
    const filtered = list.filter((ch) => {
      // Search matches name, specialty, or last message
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchesName = ch.name.toLowerCase().includes(q);
        const matchesRole = ch.roleBadge.toLowerCase().includes(q);
        const matchesMessages = ch.messages.some((m) =>
          m.text.toLowerCase().includes(q)
        );
        if (!matchesName && !matchesRole && !matchesMessages) {
          return false;
        }
      }

      // Filter by category pill
      if (activeFilter === 'unread') {
        return ch.unreadCount > 0;
      }
      if (activeFilter === 'triage') {
        return ch.category === 'triage';
      }
      if (activeFilter === 'labs') {
        return ch.category === 'labs';
      }
      if (activeFilter === 'specialists') {
        return ch.category === 'specialists';
      }

      return true;
    });

    // Pinned stays at top (Dr. Aegis)
    const pinned = filtered.filter((ch) => ch.isPinned);

    // Unpinned channels sorted dynamically by most recent message timestamp descending
    const unpinned = filtered
      .filter((ch) => !ch.isPinned)
      .sort((a, b) => {
        const timeA =
          a.messages.length > 0
            ? a.messages[a.messages.length - 1].createdAt
            : a.lastMessageTimestamp;
        const timeB =
          b.messages.length > 0
            ? b.messages[b.messages.length - 1].createdAt
            : b.lastMessageTimestamp;
        return timeB - timeA;
      });

    return { pinnedChannels: pinned, unpinnedChannels: unpinned };
  }, [channels, searchQuery, activeFilter]);

  const filterChips: { id: FilterCategory; label: string }[] = [
    { id: 'all', label: 'All' },
    { id: 'unread', label: 'Unread' },
    { id: 'triage', label: 'Triage' },
    { id: 'labs', label: 'Lab Reports' },
    { id: 'specialists', label: 'Specialists' }
  ];

  return (
    <aside
      className="w-full md:w-[30%] min-w-[340px] max-w-[420px] h-full flex flex-col border-r theme-surface z-20 select-none overflow-hidden"
      style={{
        backgroundColor: 'var(--bg-sidebar)',
        borderColor: 'var(--border-subtle)'
      }}
    >
      {/* Top Header: "Chats" + Action Icons (59px) */}
      <div
        className="h-[59px] min-h-[59px] px-4 flex items-center justify-between border-b"
        style={{
          backgroundColor: 'var(--bg-panel-header)',
          borderColor: 'var(--border-subtle)'
        }}
      >
        <h1 className="text-[22px] font-bold tracking-tight text-[var(--text-primary)]">
          Chats
        </h1>

        <div className="flex items-center gap-1">
          <motion.button
            whileTap={{ scale: 0.9 }}
            onClick={onNewConsultation}
            title="New Medical Consultation"
            className="w-10 h-10 rounded-full flex items-center justify-center text-[var(--icon-default)] hover:bg-[rgba(134,150,160,0.12)] transition-colors"
          >
            <MessageSquarePlus size={20} />
          </motion.button>

          <motion.button
            whileTap={{ scale: 0.9 }}
            onClick={onOpenMenu}
            title="Menu"
            className="w-10 h-10 rounded-full flex items-center justify-center text-[var(--icon-default)] hover:bg-[rgba(134,150,160,0.12)] transition-colors"
          >
            <MoreVertical size={20} />
          </motion.button>
        </div>
      </div>

      {/* Search Bar & Category Filter Header */}
      <div
        className="px-3 pt-2 pb-2.5 border-b"
        style={{
          backgroundColor: 'var(--bg-sidebar)',
          borderColor: 'var(--border-subtle)'
        }}
      >
        {/* Animated Search Container */}
        <div
          className="h-[35px] rounded-lg px-3 flex items-center gap-2 transition-all"
          style={{
            backgroundColor: 'var(--bg-input-search)',
            boxShadow: isSearchFocused ? '0 0 0 1px var(--brand-emerald)' : 'none'
          }}
        >
          {/* Animated Search Icon / Green Back Arrow Morph */}
          <div className="w-5 h-5 flex items-center justify-center shrink-0">
            <AnimatePresence mode="wait" initial={false}>
              {isSearchFocused ? (
                <motion.button
                  key="arrow"
                  initial={{ rotate: -90, opacity: 0 }}
                  animate={{ rotate: 0, opacity: 1 }}
                  exit={{ rotate: 90, opacity: 0 }}
                  transition={{ duration: 0.16 }}
                  onClick={() => {
                    setIsSearchFocused(false);
                    setSearchQuery('');
                  }}
                  className="text-[#00a884]"
                  title="Close Search"
                >
                  <ArrowLeft size={17} />
                </motion.button>
              ) : (
                <motion.div
                  key="search"
                  initial={{ rotate: 90, opacity: 0 }}
                  animate={{ rotate: 0, opacity: 1 }}
                  exit={{ rotate: -90, opacity: 0 }}
                  transition={{ duration: 0.16 }}
                  className="text-[var(--icon-default)]"
                >
                  <Search size={16} />
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Search Input */}
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onFocus={() => setIsSearchFocused(true)}
            onBlur={() => {
              if (!searchQuery) setIsSearchFocused(false);
            }}
            placeholder="Search symptoms, tests, or specialists"
            className="flex-1 bg-transparent border-none outline-none text-[14px] text-[var(--text-primary)] placeholder-[var(--text-muted)]"
          />

          {/* Clear Button */}
          {searchQuery.length > 0 && (
            <motion.button
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.8 }}
              onClick={() => setSearchQuery('')}
              className="text-[var(--text-muted)] hover:text-[var(--text-primary)] p-0.5"
            >
              <X size={15} />
            </motion.button>
          )}
        </div>

        {/* Category Filter Pills Row */}
        <div className="flex items-center gap-1.5 mt-2.5 overflow-x-auto no-scrollbar py-0.5">
          {filterChips.map((chip) => {
            const isActive = activeFilter === chip.id;
            return (
              <button
                key={chip.id}
                onClick={() => setActiveFilter(chip.id)}
                className="h-[26px] px-3 rounded-full text-[13px] font-medium shrink-0 transition-all duration-150 flex items-center"
                style={{
                  backgroundColor: isActive
                    ? 'var(--pill-active-bg)'
                    : 'var(--pill-idle-bg)',
                  color: isActive
                    ? 'var(--pill-active-text)'
                    : 'var(--text-secondary)'
                }}
              >
                {chip.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Specialist Bot Channel List */}
      <div className="flex-1 overflow-y-auto overflow-x-hidden relative">
        {/* Pinned Specialists (Dr. Aegis) */}
        {pinnedChannels.map((channel) => (
          <SpecialistRow
            key={channel.id}
            specialist={channel}
            isActive={channel.id === activeChannelId}
            onSelect={onSelectChannel}
          />
        ))}

        {/* Dynamic Recency-Sorted Unpinned Specialists with Framer Motion Layout Transitions */}
        {unpinnedChannels.map((channel) => (
          <SpecialistRow
            key={channel.id}
            specialist={channel}
            isActive={channel.id === activeChannelId}
            onSelect={onSelectChannel}
          />
        ))}

        {pinnedChannels.length === 0 && unpinnedChannels.length === 0 && (
          <div className="flex flex-col items-center justify-center p-8 text-center text-[var(--text-muted)] mt-8">
            <Filter size={32} className="mb-2 opacity-50" />
            <p className="text-[14px]">No specialist channels found</p>
            <button
              onClick={() => {
                setSearchQuery('');
                setActiveFilter('all');
              }}
              className="mt-3 text-[13px] text-[#00a884] font-medium hover:underline"
            >
              Reset filters
            </button>
          </div>
        )}
      </div>
    </aside>
  );
};
