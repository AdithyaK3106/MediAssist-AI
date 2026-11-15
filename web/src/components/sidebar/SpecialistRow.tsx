'use client';

import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Pin, ChevronDown } from 'lucide-react';
import { SpecialistChannel } from '@/types/chat';
import { SpecialistAvatar } from '@/components/common/SpecialistAvatar';

interface SpecialistRowProps {
  specialist: SpecialistChannel;
  isActive: boolean;
  onSelect: (id: SpecialistChannel['id']) => void;
}

export const SpecialistRow: React.FC<SpecialistRowProps> = ({
  specialist,
  isActive,
  onSelect
}) => {
  const [isHovered, setIsHovered] = useState(false);

  // Format timestamp of the last message or channel
  const getLastMessageTime = () => {
    if (specialist.messages.length > 0) {
      return specialist.messages[specialist.messages.length - 1].timestamp;
    }
    const d = new Date(specialist.lastMessageTimestamp);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
  };

  // Get preview text: typing > draft > last message
  const renderPreview = () => {
    if (specialist.isTyping) {
      return (
        <span className="text-[#00a884] font-medium flex items-center gap-1.5 animate-pulse">
          <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#00a884]" />
          typing...
        </span>
      );
    }

    if (specialist.draftText && specialist.draftText.trim().length > 0) {
      return (
        <span className="truncate">
          <span className="text-[#25d366] dark:text-[#25d366] font-semibold mr-1">
            Draft:
          </span>
          <span className="text-[var(--text-secondary)]">
            {specialist.draftText}
          </span>
        </span>
      );
    }

    if (specialist.messages.length > 0) {
      const lastMsg = specialist.messages[specialist.messages.length - 1];
      const prefix = lastMsg.sender === 'user' ? 'You: ' : '';
      return (
        <span className="text-[var(--text-secondary)] truncate">
          {prefix}{lastMsg.text.replace(/\n/g, ' ')}
        </span>
      );
    }

    return (
      <span className="text-[var(--text-muted)] italic truncate">
        No messages yet
      </span>
    );
  };

  const hasUnread = specialist.unreadCount > 0;
  const timeString = getLastMessageTime();

  return (
    <motion.div
      layout
      transition={{ type: 'spring', stiffness: 450, damping: 35 }}
      onClick={() => onSelect(specialist.id)}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      className="relative w-full h-[72px] px-[15px] flex items-center cursor-pointer select-none transition-colors duration-150"
      style={{
        backgroundColor: isActive
          ? 'var(--bg-row-active)'
          : isHovered
          ? 'var(--bg-row-hover)'
          : 'var(--bg-sidebar)'
      }}
    >
      {/* 49px Avatar with Online Indicator */}
      <SpecialistAvatar
        specialist={specialist}
        size={49}
        showOnlineDot={true}
        borderMatchColor={
          isActive
            ? 'var(--bg-row-active)'
            : isHovered
            ? 'var(--bg-row-hover)'
            : 'var(--bg-sidebar)'
        }
      />

      {/* Text block & divider */}
      <div
        className="flex-1 ml-[15px] h-full flex flex-col justify-center border-b overflow-hidden"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        {/* Top line: Name & Timestamp */}
        <div className="flex items-center justify-between w-full leading-snug">
          <h3
            className="text-[16px] font-normal truncate text-[var(--text-primary)]"
            title={specialist.name}
          >
            {specialist.name}
          </h3>
          <span
            className={`text-[12px] shrink-0 ml-2 transition-colors ${
              hasUnread
                ? 'text-[#00a884] font-semibold'
                : 'text-[var(--text-secondary)]'
            }`}
          >
            {timeString}
          </span>
        </div>

        {/* Bottom line: Role Badge, Preview & Badge / Pin */}
        <div className="flex items-center justify-between w-full mt-1 text-[14px] leading-tight">
          <div className="flex items-center gap-1.5 truncate pr-2">
            {/* Specialty Badge Pill */}
            <span
              className="text-[11px] font-semibold px-1.5 py-0.5 rounded shrink-0"
              style={{
                backgroundColor: `${specialist.avatarColor}1F`,
                color: specialist.avatarColor
              }}
            >
              {specialist.roleBadge}
            </span>

            {/* Truncated Live Preview */}
            <div className="truncate text-[13.5px]">
              {renderPreview()}
            </div>
          </div>

          {/* Right Action Stack: Pin, Unread Badge, Hover Chevron */}
          <div className="flex items-center gap-1.5 shrink-0 ml-1">
            {specialist.isPinned && (
              <span title="Pinned Specialist">
                <Pin
                  size={14}
                  className="text-[var(--text-muted)] rotate-45 shrink-0"
                />
              </span>
            )}

            {/* Scale(0) animation on unread badge dismissal */}
            <AnimatePresence mode="wait">
              {hasUnread && (
                <motion.span
                  key="unread-badge"
                  initial={{ scale: 0, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  exit={{ scale: 0, opacity: 0 }}
                  transition={{ duration: 0.16, ease: 'easeOut' }}
                  className="min-w-[20px] h-[20px] rounded-full bg-[#00a884] text-white text-[11px] font-semibold flex items-center justify-center px-1 shadow-sm"
                >
                  {specialist.unreadCount}
                </motion.span>
              )}
            </AnimatePresence>

            {/* WhatsApp Row Hover Dropdown Chevron */}
            {isHovered && !hasUnread && !specialist.isPinned && (
              <ChevronDown
                size={16}
                className="text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
              />
            )}
          </div>
        </div>
      </div>
    </motion.div>
  );
};
